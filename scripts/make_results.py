#!/usr/bin/env python3
"""Turn the checkpointed grid into every table and number in the paper.

    python scripts/make_results.py --ckpt checkpoints --out results
"""
from __future__ import annotations
import argparse, glob, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
from toaddecomp import analysis as A


def load(ckpt):
    g = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(ckpt, "*.csv")))],
                  ignore_index=True)
    return g[g.arm != "lgb+both"].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None, help="dataset cache, for the dataset table")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    g = load(a.ckpt)
    g.to_csv(os.path.join(a.out, "all_results.csv"), index=False)

    mt = A.matched_table(g)
    mt.to_csv(os.path.join(a.out, "matched_quality_rows.csv"), index=False)
    A.summarise(mt).to_csv(os.path.join(a.out, "table_compression.csv"), index=False)
    A.marginal_steps(mt).to_csv(os.path.join(a.out, "table_marginal_steps.csv"), index=False)
    A.generalisation_check(mt).to_csv(os.path.join(a.out, "generalisation_check.csv"))
    A.depth_table(g).to_csv(os.path.join(a.out, "table_depth.csv"))
    A.coding_table(g).to_csv(os.path.join(a.out, "table_coding_accuracy.csv"), index=False)
    A.budget_tests(g).to_csv(os.path.join(a.out, "table_budget_tests.csv"), index=False)
    A.anova_decomposition(g).to_csv(os.path.join(a.out, "table_anova.csv"))
    A.cross_learner(g).to_csv(os.path.join(a.out, "table_cross_learner.csv"), index=False)
    A.catboost_own(g).to_csv(os.path.join(a.out, "table_catboost_own.csv"), index=False)
    A.threshold_cardinality(g).to_csv(os.path.join(a.out, "table_threshold_size_change.csv"))
    w = (mt.groupby(["technique", "dataset"])
           .agg(depth=("depth", "mean"), mean_depth=("mean_depth", "mean"),
                max_depth_reached=("max_depth_reached", "mean"), k=("k", "median"))
           .reset_index())
    w.to_csv(os.path.join(a.out, "table_winner_depths.csv"), index=False)
    if a.cache:
        from toaddecomp import data as D
        rows = []
        for name, (task, _) in D.LOADERS.items():
            z = np.load(os.path.join(a.cache, f"{name}.npz"), allow_pickle=True)
            X, y = z["X"], z["y"]
            Xtr, *_ = D.split(task, X, y, 1)
            label = {"reg": "regression", "clf": "binary",
                     "mc": f"multiclass ({len(np.unique(y))})"}[task]
            rows.append(dict(dataset=name, rows=len(X), features=X.shape[1], task=task,
                             task_label=label, train_rows=len(Xtr)))
        order = ["breast_cancer", "kr-vs-kp", "mushroom", "covertype_binary",
                 "covertype_multiclass", "wine_quality", "california_housing", "kin8nm"]
        ds = pd.DataFrame(rows).set_index("dataset").loc[order].reset_index()
        ds.to_csv(os.path.join(a.out, "dataset_summary.csv"), index=False)
        alld = D.load_all(a.cache, verbose=False)
        sg, sh = A.sensitivity_table(alld)
        sg.to_csv(os.path.join(a.out, "sensitivity.csv"))
        sh.to_csv(os.path.join(a.out, "sensitivity_hybrid.csv"))
    counts = dict(rows=len(g),
                  lgb_fitted=int(((g.arm == "lgb")).sum()),
                  lgb_scored=int(g.arm.str.startswith("lgb").sum()),
                  cb_fitted=int((g.arm == "catboost_oblivious").sum()),
                  seeds=g.groupby("dataset").seed.nunique().to_dict())
    json.dump(counts, open(os.path.join(a.out, "counts.json"), "w"), indent=1)
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
