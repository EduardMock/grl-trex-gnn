#!/usr/bin/env python
"""Experiment 3: Information propagation (over-smoothing)

Sweeps depth with `jump` on/off across seeds, recording test R2 and the
Dirichlet energy of the trained embeddings, then pickles the results for the
analysis notebook (3_2_information_propagation_analysis.ipynb).

    python 3_1_information_propagation_train.py          # full run
    python 3_1_information_propagation_train.py --fast   # tiny smoke run
"""
import sys, os, time, pickle, argparse
sys.path.insert(0, "src")
import numpy as np
import trex_gnn as tg

ap = argparse.ArgumentParser()
ap.add_argument("--fast", action="store_true", help="smoke config to check the pipeline")
ap.add_argument("--out", default="runs/exp3/results.pkl")
args = ap.parse_args()
print("device:", tg.device)

# --- CONFIG (mirrors the notebook) ---
TARGET = "dipole"
BASE_HIDDEN, HYPER_HIDDEN = 256, 130
PROP_MODES = ["angle", "hyper"]
DEPTHS = [1, 3, 5, 7, 9]
SEEDS  = [11, 22, 33]
N_TRAIN, EPOCHS, N_VAL, N_TEST, BATCH, LR = 3000, 30, 1000, 1000, 64, 1e-3
HID = {m: BASE_HIDDEN for m in PROP_MODES}
HID["hyper"] = HYPER_HIDDEN

if args.fast:
    DEPTHS, SEEDS = [1, 3], [0]
    N_TRAIN, EPOCHS, N_VAL, N_TEST = 200, 2, 200, 200


def depth_point(mode, d, jump):
    "Train across SEEDS; return per-seed lists (test R2, Dirichlet energy of trained embeddings)."
    vl = tg.construct_loader(TARGET, "val", mode, shuffle=False, batch_size=BATCH, n=N_VAL)
    r2s, energies = [], []
    for seed in SEEDS:
        res = tg.run_training(TARGET, mode, epochs=EPOCHS, n_train=N_TRAIN, depth=d, hidden=HID[mode],
                              n_val=N_VAL, n_test=N_TEST, batch_size=BATCH, lr=LR, jump=jump, seed=seed)
        r2s.append(res["test_r2"])
        energies.append(tg.dirichlet_energy(res["net"], vl))
    return r2s, energies


t0 = time.time()
prop = {}
for mode in PROP_MODES:
    for jump in (False, True):
        for d in DEPTHS:
            r2s, energies = depth_point(mode, d, jump)
            prop[(mode, jump, d)] = {"r2": r2s, "energy": energies}
            print(f"{mode:6s} jump={int(jump)} depth={d}  R2 {np.mean(r2s):.3f}±{np.std(r2s):.3f}  "
                  f"Dirichlet {np.mean(energies):.3f}±{np.std(energies):.3f}  [{time.time()-t0:.0f}s]", flush=True)

config = dict(TARGET=TARGET, PROP_MODES=PROP_MODES, DEPTHS=DEPTHS, SEEDS=SEEDS,
              N_TRAIN=N_TRAIN, EPOCHS=EPOCHS, N_VAL=N_VAL, N_TEST=N_TEST)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "wb") as f:
    pickle.dump({"config": config, "prop": prop}, f)
print(f"\nsaved {args.out}  ({time.time()-t0:.0f}s total)")
