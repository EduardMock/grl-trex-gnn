#!/usr/bin/env python
"""Experiment 2: Inductive bias

Trains the ladder (dipole + the gap control, over every rung) and runs the
sample-efficiency sweep, then pickles the results for the analysis

    python 2_1_inductive_bias_train.py            # full run 
    python 2_1_inductive_bias_train.py --fast     # tiny smoke run 
"""
import sys, os, time, pickle, argparse
sys.path.insert(0, "src")
import numpy as np
import trex_gnn as tg

ap = argparse.ArgumentParser()
ap.add_argument("--fast", action="store_true", help="smoke config to check the pipeline")
ap.add_argument("--out", default="runs/exp2/results.pkl")
args = ap.parse_args()
print("device:", tg.device)

# --- CONFIG (mirrors the notebook) ---
TARGET, CONTROL = "dipole", "gap"
BASE_HIDDEN, DEPTH = 256, 5
HYPER_HIDDEN = 130
MODES   = ["node", "bond", "distance", "angle", "concat", "edgetype", "hyper"]
BATCH, LR, N_VAL, N_TEST = 64, 1e-3, 6338, 6337
LADDER_NTRAIN, LADDER_EPOCHS = 50700, 100
SE_MODES  = ["node", "distance", "angle", "hyper"]
SE_NTRAIN = [300, 1000, 3000, 10000, 20000, 30000]
SEEDS     = [11, 22, 33]
LADDER_SEED = 11
SE_EPOCHS = 10
HID = {m: BASE_HIDDEN for m in MODES}
HID["hyper"] = HYPER_HIDDEN

if args.fast:
    MODES, SE_MODES = ["node", "angle"], ["node", "angle"]
    LADDER_NTRAIN, LADDER_EPOCHS = 200, 2
    SE_NTRAIN, SEEDS, SE_EPOCHS = [100, 300], [0], 2
    N_VAL = N_TEST = 200


def train(target, mode, n, epochs, seed=LADDER_SEED):
    return tg.run_training(target, mode, epochs=epochs, n_train=n, depth=DEPTH, hidden=HID[mode],
                           n_val=N_VAL, n_test=N_TEST, batch_size=BATCH, lr=LR, seed=seed)

def keep(res):
    return {k: res[k] for k in ("test_r2", "test_rmse", "test_y", "test_pred", "params")}


t0 = time.time()

ladder = {}
for target in (TARGET, CONTROL):
    for mode in MODES:
        res = train(target, mode, LADDER_NTRAIN, LADDER_EPOCHS)
        ladder[(target, mode)] = keep(res)
        print(f"ladder  {target:7s} {mode:9s} R2 {res['test_r2']:.3f}  [{time.time()-t0:.0f}s]", flush=True)

r2 = {m: {n: [] for n in SE_NTRAIN} for m in SE_MODES}
for m in SE_MODES:
    for n in SE_NTRAIN:
        for s in SEEDS:
            r2[m][n].append(train(TARGET, m, n, SE_EPOCHS, seed=s)["test_r2"])
        print(f"sweep   {m:9s} n={n:6d}  R2 {np.mean(r2[m][n]):.3f} +- {np.std(r2[m][n]):.3f}  [{time.time()-t0:.0f}s]", flush=True)

config = dict(TARGET=TARGET, CONTROL=CONTROL, MODES=MODES, SE_MODES=SE_MODES,
              SE_NTRAIN=SE_NTRAIN, SEEDS=SEEDS, LADDER_SEED=LADDER_SEED,
              LADDER_NTRAIN=LADDER_NTRAIN, LADDER_EPOCHS=LADDER_EPOCHS, SE_EPOCHS=SE_EPOCHS)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "wb") as f:
    pickle.dump({"config": config, "ladder": ladder, "r2": r2}, f)
print(f"\nsaved {args.out}  ({time.time()-t0:.0f}s total)")
