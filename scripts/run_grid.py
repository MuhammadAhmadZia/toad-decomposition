#!/usr/bin/env python3
"""Run the version-2 grid, one (dataset, seed) cell at a time, checkpointed.

    python scripts/run_grid.py --ckpt checkpoints                # all, 12 seeds
    python scripts/run_grid.py --ckpt checkpoints --seeds 1      # smoke test
    python scripts/run_grid.py --datasets kin8nm wine_quality

Each finished cell is written to the checkpoint folder before the next starts,
so an interrupted run resumes where it stopped. On Colab, point --ckpt and
--cache at a Google Drive folder.
"""
from __future__ import annotations
import argparse, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
from toaddecomp import data, experiment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 13)))
    ap.add_argument("--datasets", nargs="+", default=list(data.LOADERS))
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--ckpt", default="checkpoints")
    ap.add_argument("--out", default=None, help="write all_results.csv here at the end")
    ap.add_argument("--skip-catboost", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.ckpt, exist_ok=True)

    t0 = time.time()
    all_ds = data.load_all(args.cache)
    parts = []
    for ds in args.datasets:
        task, X, y = all_ds[ds]
        for seed in args.seeds:
            t = time.time()
            parts.append(experiment.run_lightgbm_cell(ds, task, X, y, seed, args.ckpt))
            t_lgb = time.time() - t
            if not args.skip_catboost:
                t = time.time()
                parts.append(experiment.run_catboost_cell(ds, task, X, y, seed, args.ckpt))
                t_cb = time.time() - t
            else:
                t_cb = 0.0
            print(f"{ds:22s} seed {seed:2d}  lightgbm {t_lgb:6.1f}s  catboost {t_cb:5.1f}s  "
                  f"total {(time.time() - t0) / 60:6.1f} min", flush=True)
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        grid = pd.concat(parts, ignore_index=True)
        grid.to_csv(os.path.join(args.out, "all_results.csv"), index=False)
        print(f"{len(grid)} rows -> {args.out}/all_results.csv")


if __name__ == "__main__":
    main()
