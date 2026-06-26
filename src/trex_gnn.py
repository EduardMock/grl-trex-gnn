"""Architectures + helpers for the T-REX cis/trans GNN study 
"""
import json
import hashlib
from collections import defaultdict, deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_mean_pool

from trex.parse_full import parse_trex_full_string
from trex.trex2mol import SiteKey, trex_to_mol
from trex.geometry import get_ideal_cis_cos

device = "cuda" if torch.cuda.is_available() else "cpu"   
PT = Chem.GetPeriodicTable()


# ============================================================ featurization 
ELEMENTS = ['H', 'C', 'N', 'O', 'F', 'P', 'S', 'Cl', 'Br', 'I',
            'Fe', 'Ru', 'Co', 'Rh', 'Ir', 'Ni', 'Pd', 'Pt', 'Cu', 'Zn',
            'Ti', 'V', 'Cr', 'Mn', 'Mo', 'W', 'Re', 'Os', 'Au', 'Ag',
            'B', 'Si', 'As', 'Se', 'Sc', 'Y', 'Zr', 'Nb', 'Tc', 'Hf', 'Ta', 'Cd', 'Hg']


def onek_encoding_unk(value, choices):
    enc = [0] * (len(choices) + 1)
    enc[choices.index(value) if value in choices else -1] = 1
    return enc


def atom_features(atom):
    return (onek_encoding_unk(atom.GetSymbol(), ELEMENTS)
            + onek_encoding_unk(atom.GetTotalDegree(), [0, 1, 2, 3, 4, 5, 6])
            + onek_encoding_unk(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])
            + [int(atom.GetIsAromatic())]
            + [atom.GetMass() * 0.01])


def bond_features(bond):
    bt = bond.GetBondType()
    return [0,
            int(bt == Chem.BondType.SINGLE),
            int(bt == Chem.BondType.DOUBLE),
            int(bt == Chem.BondType.TRIPLE),
            int(bt == Chem.BondType.DATIVE),
            int(bond.GetIsConjugated())]


# ============================================================ trex 2 mol
def trex_mol(trex_str):
    "Parse a T-REX string into (topology T, molecule wrapper t2m)."
    T = parse_trex_full_string(trex_str)
    t2m = trex_to_mol(trex_str, add_haptic_centroids=False,
                      set_metal_formal_charge_from_ox=True,
                      annotate_props=False, sanitize=True)
    return T, t2m


def y_tensor(y):
    return None if y is None else torch.tensor([float(y)], dtype=torch.float)


def strip_trans(mol, metal_idx):
    "Drop the virtual zero-order trans bonds."
    rw = Chem.RWMol(mol)
    drop = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
            for b in mol.GetBonds()
            if b.GetBondType() == Chem.BondType.ZERO
            and metal_idx not in (b.GetBeginAtomIdx(), b.GetEndAtomIdx())]
    for i, j in drop:
        rw.RemoveBond(i, j)
    m = rw.GetMol()
    Chem.SanitizeMol(m, Chem.SanitizeFlags.SANITIZE_SETAROMATICITY
                     | Chem.SanitizeFlags.SANITIZE_SETCONJUGATION
                     | Chem.SanitizeFlags.SANITIZE_SYMMRINGS)
    return m


# ============================================================ geometry
def site_key(s):
    return (s.lig, tuple(sorted(s.atoms)))


def ideal_cos_pair(T, site_i, site_j, is_trans, all_angles):
    "Ideal cos(L-M-L). trans -> -1. cis -> geometry angle if all_angles, else 0 (trans-only assignment)."
    if is_trans:
        return -1.0
    if not all_angles:
        return 0.0
    singles = {site_key(s): k for k, s in enumerate(T.singles)}
    ki, kj = site_key(site_i), site_key(site_j)
    return get_ideal_cis_cos(
        geometry=T.get_geo_type(),
        site_i_in_trans=ki not in singles,
        site_j_in_trans=kj not in singles,
        site_i_singles_idx=singles.get(ki),
        site_j_singles_idx=singles.get(kj),
        n_singles=len(T.singles),
    )


def site_geometry(T, t2m, all_angles):
    "Return (sites, satoms, atom_to_site, ideal_cos, is_trans). all_angles: every cis angle vs trans-only."
    def atoms_for(s):
        return t2m.site_to_atoms_global.get(SiteKey(lig=s.lig, atoms=tuple(sorted(s.atoms))), [])

    sites, satoms = [], []
    for s in T.singles:
        if atoms_for(s):
            sites.append(s)
            satoms.append(atoms_for(s))
    for a, b in T.pairs:
        for s in (a, b):
            if atoms_for(s):
                sites.append(s)
                satoms.append(atoms_for(s))

    atom_to_site = {g: s for s, atoms in zip(sites, satoms) for g in atoms}
    trans = {tuple(sorted([site_key(a), site_key(b)])) for a, b in T.pairs}

    def is_trans(si, sj):
        return tuple(sorted([site_key(si), site_key(sj)])) in trans

    def ideal_cos(si, sj):
        return ideal_cos_pair(T, si, sj, is_trans(si, sj), all_angles)

    return sites, satoms, atom_to_site, ideal_cos, is_trans


def ml_distance(bond, metal_idx, mol):
    "Ideal M-L length: sum of metal and donor covalent radii."
    i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
    donor = j if i == metal_idx else i
    return (PT.GetRcovalent(mol.GetAtomWithIdx(metal_idx).GetAtomicNum())
            + PT.GetRcovalent(mol.GetAtomWithIdx(donor).GetAtomicNum()))


# ============================================================ graph builders
def node_x(mol):
    return torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)


def bond_edges(mol):
    "Undirected bonds as a bidirectional edge_index plus per-edge bond features."
    src, dst, feats = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = bond_features(b)
        src += [i, j]
        dst += [j, i]
        feats += [f, f]
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(feats, dtype=torch.float)
    return edge_index, edge_attr


def atom_graph(T, t2m, y=None):
    "Mode `node`: atoms are nodes, bonds are edges, no geometry."
    mol = strip_trans(t2m.mol, t2m.metal_idx)
    edge_index, edge_attr = bond_edges(mol)
    return Data(x=node_x(mol), edge_index=edge_index, edge_attr=edge_attr, y=y_tensor(y))


def line_graph(T, t2m, mode, y, all_angles):
    "Bonds become nodes. Bonds sharing an atom become edges."
    geom = "angle" if mode in ("concat", "edgetype", "edgetype_concat") else mode
    use_concat = mode in ("concat", "edgetype_concat")
    typed = mode in ("edgetype", "edgetype_concat")
    mol = strip_trans(t2m.mol, t2m.metal_idx)
    m = t2m.metal_idx
    af = [atom_features(a) for a in mol.GetAtoms()]
    bonds = list(mol.GetBonds())
    _, _, atom_to_site, ideal_cos, is_trans = site_geometry(T, t2m, all_angles)

    nf = []
    for bnd in bonds:
        i, j = bnd.GetBeginAtomIdx(), bnd.GetEndAtomIdx()
        if use_concat:
            a0, a1 = sorted((i, j), key=lambda k: (k != m, mol.GetAtomWithIdx(k).GetAtomicNum()))
            endpoints = af[a0] + af[a1]
        else:
            endpoints = (np.array(af[i]) + np.array(af[j])).tolist()
        dist = ml_distance(bnd, m, mol) if (geom in ("distance", "angle") and m in (i, j)) else 0.0
        nf.append(bond_features(bnd) + endpoints + [dist])
    x = torch.tensor(nf, dtype=torch.float)

    inc = defaultdict(list)
    for bi, bnd in enumerate(bonds):
        inc[bnd.GetBeginAtomIdx()].append(bi)
        inc[bnd.GetEndAtomIdx()].append(bi)

    def donor_site(bnd):
        i, j = bnd.GetBeginAtomIdx(), bnd.GetEndAtomIdx()
        return atom_to_site.get(j if i == m else i)

    src, dst, ea = [], [], []
    for atom, blist in inc.items():
        is_clique = 1.0 if atom == m else 0.0
        for a in range(len(blist)):
            for c in range(a + 1, len(blist)):
                u, v = blist[a], blist[c]
                cos, trans_flag = 0.0, 0.0
                if is_clique and geom == "angle":
                    su, sv = donor_site(bonds[u]), donor_site(bonds[v])
                    if su is not None and sv is not None:
                        cos = ideal_cos(su, sv)
                        trans_flag = 1.0 if is_trans(su, sv) else 0.0
                f = [is_clique, cos, trans_flag] if typed else [is_clique, cos]
                src += [u, v]
                dst += [v, u]
                ea += [f, f]

    width = 3 if typed else 2
    edge_index = torch.tensor([src, dst], dtype=torch.long) if src else torch.zeros((2, 0), dtype=torch.long)
    edge_attr = torch.tensor(ea, dtype=torch.float) if ea else torch.zeros((0, width), dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y_tensor(y))


class HyperData(Data):
    "Batches hyperedges: node ids and hyperedge ids each get their own offset."
    def __inc__(self, key, value, *args, **kwargs):
        if key == "edge_index":
            return int(self.num_nodes)
        if key == "he_index":
            return torch.tensor([[int(getattr(self, "num_nodes", 0))],
                                 [int(getattr(self, "num_hyperedges", 0))]], dtype=torch.long)
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        return 1 if key in ("edge_index", "he_index") else 0


def hyper_graph(T, t2m, y, all_angles):
    "Mode `hyper`: one hyperedge per site pair, members tagged role A/metal/B with a trans flag and cos."
    mol = strip_trans(t2m.mol, t2m.metal_idx)
    m = t2m.metal_idx
    edge_index, edge_attr = bond_edges(mol)
    sites, satoms, _, ideal_cos, is_trans = site_geometry(T, t2m, all_angles)

    he_node, he_id, he_role, he_type, he_cos = [], [], [], [], []
    for i in range(len(sites)):
        for j in range(i + 1, len(sites)):
            hid = len(he_type)
            he_type.append(1 if is_trans(sites[i], sites[j]) else 0)
            he_cos.append(ideal_cos(sites[i], sites[j]))
            for g in satoms[i]:
                he_node.append(g)
                he_id.append(hid)
                he_role.append(0)
            he_node.append(m)
            he_id.append(hid)
            he_role.append(1)
            for g in satoms[j]:
                he_node.append(g)
                he_id.append(hid)
                he_role.append(2)

    H = len(he_type)
    data = HyperData(
        x=node_x(mol), edge_index=edge_index, edge_attr=edge_attr,
        he_index=torch.tensor([he_node, he_id], dtype=torch.long) if H else torch.zeros((2, 0), dtype=torch.long),
        he_role=torch.tensor(he_role, dtype=torch.long) if H else torch.zeros((0,), dtype=torch.long),
        he_type=torch.tensor(he_type, dtype=torch.long) if H else torch.zeros((0,), dtype=torch.long),
        he_ideal_cos=torch.tensor(he_cos, dtype=torch.float) if H else torch.zeros((0,), dtype=torch.float),
        num_hyperedges=H, y=y_tensor(y))
    data.num_nodes = int(data.x.size(0))
    return data


def make_graph(trex_str, mode, y=None, all_angles=True):
    "Build the graph for a rung. `all_angles` is the geometry knob (default = full angles)."
    T, t2m = trex_mol(trex_str)
    if mode == "node":
        return atom_graph(T, t2m, y)
    if mode in ("bond", "distance", "angle", "concat", "edgetype", "edgetype_concat"):
        return line_graph(T, t2m, mode, y, all_angles)
    if mode == "hyper":
        return hyper_graph(T, t2m, y, all_angles)
    raise ValueError(f"unknown mode {mode}")


def load_split(target, split="train"):
    rows = []
    with open(f"splits/{target}/{split}.jsonl") as f:
        for line in f:
            r = json.loads(line)
            rows.append((r["text"], r.get("y")))
    return rows


# ============================================================ dataset / loader
class ChemDataset(Dataset):
    def __init__(self, trex, labels, mode, all_angles):
        super().__init__()
        self.trex, self.labels, self.mode = trex, labels, mode
        self.all_angles, self._cache = all_angles, {}

    def get(self, key):
        if key not in self._cache:
            self._cache[key] = make_graph(self.trex[key], self.mode, self.labels[key],
                                          all_angles=self.all_angles)
        return self._cache[key]

    def len(self):
        return len(self.trex)


def construct_loader(target, split, mode, shuffle, batch_size, n=None, all_angles=True):
    rows = load_split(target, split)
    if n is not None:
        rows = rows[:n]
    trex = [t for t, _ in rows]
    labels = [y for _, y in rows]
    return DataLoader(ChemDataset(trex, labels, mode, all_angles),
                      batch_size=batch_size, shuffle=shuffle, num_workers=0)


# ============================================================ models
def gine_mlp(hidden):
    return nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))


class EdgeEncoder(nn.Module):
    "Lift edge features to the node width so GINE can add them to messages."
    def __init__(self, edge_dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(edge_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))

    def forward(self, e):
        return self.net(e)


class GINEBackbone(nn.Module):
    "Shared core: embed nodes/edges, run `depth` residual GINEConv layers, optional jumping knowledge."
    def __init__(self, node_dim, edge_dim, hidden, depth, jump=False):
        super().__init__()
        self.jump = jump
        self.node_init = nn.Linear(node_dim, hidden)
        self.edge_enc = EdgeEncoder(edge_dim, hidden)
        self.convs = nn.ModuleList([GINEConv(gine_mlp(hidden)) for _ in range(depth)])
        if jump:
            self.jk = nn.Linear(hidden * depth, hidden)

    def forward(self, x, edge_index, edge_attr, batch):
        h = F.relu(self.node_init(x))
        e = self.edge_enc(edge_attr)
        hs = []
        for conv in self.convs:
            h = F.relu(h + conv(h, edge_index, e))
            hs.append(h)
        if self.jump:
            h = F.relu(self.jk(torch.cat(hs, dim=1)))
        return h


class NodeMPNN(nn.Module):
    "Rung `node`: GINE on the atom graph, no geometry."
    def __init__(self, node_dim, edge_dim, hidden, depth, jump=False):
        super().__init__()
        self.backbone = GINEBackbone(node_dim, edge_dim, hidden, depth, jump)
        self.ffn = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def node_embeddings(self, data):
        return self.backbone(data.x, data.edge_index, data.edge_attr, data.batch)

    def pooled(self, data):
        return global_mean_pool(self.node_embeddings(data), data.batch)

    def forward(self, data):
        return self.ffn(self.pooled(data)).squeeze(-1)


class DMPNN(nn.Module):
    "Rungs `bond`/`distance`/`angle`/`concat`: the same GINE backbone on the line graph."
    def __init__(self, node_dim, edge_dim, hidden, depth, jump=False):
        super().__init__()
        self.backbone = GINEBackbone(node_dim, edge_dim, hidden, depth, jump)
        self.ffn = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def node_embeddings(self, data):
        return self.backbone(data.x, data.edge_index, data.edge_attr, data.batch)

    def pooled(self, data):
        return global_mean_pool(self.node_embeddings(data), data.batch)

    def forward(self, data):
        return self.ffn(self.pooled(data)).squeeze(-1)


class TypedEdgeEncoder(nn.Module):
    "Clique edges get a learned trans/cis embedding plus a cos MLP and columns are [is_clique, cos, is_trans]."
    def __init__(self, hidden):
        super().__init__()
        self.type_emb = nn.Embedding(3, hidden)
        self.cos_enc = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(), nn.Linear(hidden, hidden))

    def forward(self, edge_attr):
        is_clique = edge_attr[:, 0:1]
        cos = edge_attr[:, 1:2]
        type_id = (edge_attr[:, 0] * (1.0 + edge_attr[:, 2])).long()
        return self.type_emb(type_id) + self.cos_enc(cos) * is_clique


class DMPNNTyped(DMPNN):
    "Rung `edgetype`: line graph with `angle` geometry but a learned trans/cis edge embedding."
    def __init__(self, node_dim, edge_dim, hidden, depth, jump=False):
        super().__init__(node_dim, edge_dim, hidden, depth, jump)
        self.backbone.edge_enc = TypedEdgeEncoder(hidden)


class HyperConv(nn.Module):
    "One hyperedge round: mean-pool A/metal/B roles, encode (type + angle), message back to members."
    def __init__(self, d):
        super().__init__()
        self.type_emb = nn.Embedding(2, d)
        self.cos_enc = nn.Sequential(nn.Linear(1, d), nn.ReLU(), nn.Linear(d, d))
        self.he_mlp = nn.Sequential(nn.Linear(4 * d, d), nn.ReLU(), nn.Linear(d, d))
        self.to_node = nn.Linear(d, d)

    def _role_mean(self, x, node_ids, he_ids, mask, H):
        out = torch.zeros(H, x.size(1), device=x.device)
        if not mask.any():
            return out
        cnt = torch.zeros(H, 1, device=x.device)
        out.index_add_(0, he_ids[mask], x[node_ids[mask]])
        cnt.index_add_(0, he_ids[mask], torch.ones(int(mask.sum()), 1, device=x.device))
        return out / cnt.clamp_min(1.0)

    def forward(self, x, he_index, he_type, he_role, he_cos):
        if he_index.numel() == 0:
            return torch.zeros_like(x)
        node_ids, he_ids = he_index[0], he_index[1]
        H = he_type.size(0)
        a = self._role_mean(x, node_ids, he_ids, he_role == 0, H)
        mtl = self._role_mean(x, node_ids, he_ids, he_role == 1, H)
        b = self._role_mean(x, node_ids, he_ids, he_role == 2, H)
        enc = self.type_emb(he_type) + self.cos_enc(he_cos.unsqueeze(-1))
        he = self.he_mlp(torch.cat([a, mtl, b, enc], dim=1))
        msg = self.to_node(he)
        agg = torch.zeros_like(x)
        cnt = torch.zeros(x.size(0), 1, device=x.device)
        agg.index_add_(0, node_ids, msg[he_ids])
        cnt.index_add_(0, node_ids, torch.ones(node_ids.size(0), 1, device=x.device))
        return agg / cnt.clamp_min(1.0)


class HyperMPNN(nn.Module):
    "Rung `hyper`: the GINE bond backbone with a parallel HyperConv pass each layer for 3-body trans/cis."
    def __init__(self, node_dim, edge_dim, hidden, depth, jump=False):
        super().__init__()
        self.jump = jump
        self.node_init = nn.Linear(node_dim, hidden)
        self.edge_enc = EdgeEncoder(edge_dim, hidden)
        self.bonds = nn.ModuleList([GINEConv(gine_mlp(hidden)) for _ in range(depth)])
        self.blocks = nn.ModuleList([HyperConv(hidden) for _ in range(depth)])
        if jump:
            self.jk = nn.Linear(hidden * depth, hidden)
        self.ffn = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def node_embeddings(self, data):
        x = F.relu(self.node_init(data.x))
        e = self.edge_enc(data.edge_attr)
        xs = []
        for bond, blk in zip(self.bonds, self.blocks):
            x = F.relu(x + bond(x, data.edge_index, e))
            x = x + blk(x, data.he_index, data.he_type, data.he_role, data.he_ideal_cos)
            xs.append(x)
        if self.jump:
            x = F.relu(self.jk(torch.cat(xs, dim=1)))
        return x

    def pooled(self, data):
        return global_mean_pool(self.node_embeddings(data), data.batch)

    def forward(self, data):
        return self.ffn(self.pooled(data)).squeeze(-1)


# ============================================================ build + param matching 

def n_params(model):
    return sum(p.numel() for p in model.parameters())


def build_model(mode, sample, hidden, depth, jump=False):
    "Instantiate the model for a rung. hidden/depth are chosen by the notebook."
    nd, ed = sample.x.shape[1], sample.edge_attr.shape[1]
    if mode == "node":
        return NodeMPNN(nd, ed, hidden, depth, jump=jump)
    if mode in ("bond", "distance", "angle", "concat"):
        return DMPNN(nd, ed, hidden, depth, jump=jump)
    if mode in ("edgetype", "edgetype_concat"):
        return DMPNNTyped(nd, ed, hidden, depth, jump=jump)
    if mode == "hyper":
        return HyperMPNN(nd, ed, hidden, depth, jump=jump)
    raise ValueError(mode)




# ============================================================ helpers 
def strip_trans_encoding(trex_str):
    "Drop every trans grouping -> same 2D graph as the trans form."
    head, mp = trex_str.split("MAP:")
    return head + "MAP:" + mp.replace("(", "").replace(")", "").replace(";", ",")


def wl_hash(trex_str, rounds=3):
    "1-WL colour-refinement hash of the atom graph."
    g = make_graph(trex_str, "node")
    c = [hashlib.md5(np.round(x.numpy(), 3).tobytes()).hexdigest()[:8] for x in g.x]
    adj = defaultdict(list)
    for a, b in g.edge_index.t().tolist():
        adj[a].append(b)
    for _ in range(rounds):
        c = [hashlib.md5((c[v] + "|" + ",".join(sorted(c[u] for u in adj[v]))).encode()).hexdigest()[:8]
             for v in range(len(c))]
    return hashlib.md5("|".join(sorted(c)).encode()).hexdigest()[:12]


def metal_hops(trex_str):
    "BFS hop-distance from the metal on the trans-stripped atom graph: {atom_idx: hops}."
    _, t2m = trex_mol(trex_str)
    m = t2m.metal_idx
    mol = strip_trans(t2m.mol, m)
    adj = defaultdict(list)
    for b in mol.GetBonds():
        adj[b.GetBeginAtomIdx()].append(b.GetEndAtomIdx())
        adj[b.GetEndAtomIdx()].append(b.GetBeginAtomIdx())
    dist, q = {m: 0}, deque([m])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


@torch.no_grad()
def pooled_embedding(model, data):
    "Pooled graph embedding for a single Data."
    b = next(iter(DataLoader([data], batch_size=1))).to(device)
    return model.pooled(b)


def make_embedder(hidden, depth, ref_trex, seed=0):
    "Cached untrained-model embedder: returns embed(mode, trex) using one fixed model per mode (ref_trex fixes input dims)."
    models = {}
    def embed(mode, trex):
        if mode not in models:
            torch.manual_seed(seed)
            h = hidden[mode] if isinstance(hidden, dict) else hidden
            models[mode] = build_model(mode, make_graph(ref_trex, mode), hidden=h, depth=depth).to(device).eval()
        return pooled_embedding(models[mode], make_graph(trex, mode))
    return embed


@torch.no_grad()
def dirichlet_energy(model, loader):
    "Normalised Dirichlet energy of node embeddings (lower = more over-smoothed)."
    model.eval()
    tot, k = 0.0, 0
    for data in loader:
        data = data.to(device)
        h = model.node_embeddings(data)
        ei = data.edge_index
        if ei.size(1) == 0:
            continue
        diff = h[ei[0]] - h[ei[1]]
        tot += float((diff * diff).sum(1).mean() / ((h * h).sum(1).mean() + 1e-9))
        k += 1
    return tot / max(k, 1)






# ============================================================ training 
class Standardizer:
    def __init__(self, mean, std):
        self.mean, self.std = mean, std

    def __call__(self, x, rev=False):
        return x * self.std + self.mean if rev else (x - self.mean) / self.std


def train_epoch(model, loader, opt, stdzer):
    model.train()
    for data in loader:
        data = data.to(device)
        opt.zero_grad()
        loss = F.mse_loss(model(data), stdzer(data.y))
        loss.backward()
        opt.step()


@torch.no_grad()
def evaluate(model, loader, stdzer):
    from sklearn.metrics import r2_score
    model.eval()
    ys, preds = [], []
    for data in loader:
        data = data.to(device)
        preds += stdzer(model(data), rev=True).cpu().tolist()
        ys += data.y.cpu().tolist()
    ys, preds = np.array(ys), np.array(preds)
    rmse = float(np.sqrt(np.mean((ys - preds) ** 2)))
    return rmse, r2_score(ys, preds), ys, preds


def run_training(target, mode, *, epochs, n_train, depth, hidden,
                 n_val, n_test, batch_size, lr, jump=False, all_angles=True, seed=7, verbose=False):
    torch.manual_seed(seed)
    tl = construct_loader(target, "train", mode, shuffle=True, batch_size=batch_size, n=n_train, all_angles=all_angles)
    vl = construct_loader(target, "val", mode, shuffle=False, batch_size=batch_size, n=n_val, all_angles=all_angles)
    el = construct_loader(target, "test", mode, shuffle=False, batch_size=batch_size, n=n_test, all_angles=all_angles)

    ys_tr = np.array(tl.dataset.labels, dtype=float)
    stdzer = Standardizer(ys_tr.mean(), ys_tr.std())

    net = build_model(mode, tl.dataset[0], hidden=hidden, depth=depth, jump=jump).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    history = {"train_rmse": [], "val_rmse": [], "val_r2": []}
    best_val_rmse, best_state, best_ep = float("inf"), None, -1
    for ep in range(epochs):
        train_epoch(net, tl, opt, stdzer)
        tr_rmse, _, _, _ = evaluate(net, tl, stdzer)
        va_rmse, va_r2, _, _ = evaluate(net, vl, stdzer)
        history["train_rmse"].append(tr_rmse)
        history["val_rmse"].append(va_rmse)
        history["val_r2"].append(va_r2)
        if va_rmse < best_val_rmse:  # keep the best-on-val checkpoint (guards against late-epoch divergence)
            best_val_rmse, best_ep = va_rmse, ep
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if verbose:
            print(f"  ep {ep:2d}  train RMSE {tr_rmse:.3f}  val RMSE {va_rmse:.3f}  val R2 {va_r2:.3f}")

    if best_state is not None:  # restore best-on-val weights before scoring test
        net.load_state_dict(best_state)
    te_rmse, te_r2, te_y, te_pred = evaluate(net, el, stdzer)
    if verbose:
        print(f"  TEST  {target}/{mode}: RMSE {te_rmse:.3f}  R2 {te_r2:.3f}  (best-on-val ep {best_ep})  params {n_params(net):,}")
    return {"history": history, "test_rmse": te_rmse, "test_r2": te_r2, "best_ep": best_ep,
            "test_y": te_y, "test_pred": te_pred, "params": n_params(net), "net": net}


def lab(m):
    "Display label for figures (presentation helper, not a study setting)."
    return {"bond": "L(G)", "distance": "L(G)+distance", "angle": "L(G)+angle",
            "concat": "L(G)+concat", "edgetype": "L(G)+edgetype"}.get(m, m)
