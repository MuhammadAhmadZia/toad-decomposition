"""Test-quality effect of storing thresholds and leaf values at 32 bits.

Every compact layout, like the float32 baseline, holds thresholds as float32,
whereas LightGBM compares inputs with 64-bit thresholds. For one seed, every
benchmark and every structure and ensemble size at 255 bins, this script scores
the model once with LightGBM and once with its thresholds and leaf values
rounded to float32, and writes the difference in test quality.

Usage: python scripts/check_float32_thresholds.py --cache DIR --out FILE [--seed 1]
"""
from __future__ import annotations
import argparse
import copy
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from toaddecomp.data import load_all, split                  # noqa: E402
from toaddecomp.experiment import STRUCT, N_EST               # noqa: E402
from toaddecomp.metrics import score                          # noqa: E402
from toaddecomp.trees import tree_roots, predict_raw, is_leaf  # noqa: E402


def to_f32(roots):
    roots = copy.deepcopy(roots)
    for r in roots:
        stack = [r]
        while stack:
            n = stack.pop()
            if is_leaf(n):
                n["leaf_value"] = float(np.float32(n["leaf_value"]))
            else:
                n["threshold"] = float(np.float32(n["threshold"]))
                stack += [n["left_child"], n["right_child"]]
    return roots


def decisions(task, raw):
    if task == "mc":
        return raw.argmax(1)
    if task == "clf":
        return (raw > 0).astype(int)
    return None


def main(cache, out, seed=1, threads=2):
    rows = []
    for ds, (task, X, y) in load_all(cache, verbose=False).items():
        Xtr, Xva, Xte, ytr, yva, yte = split(task, X, y, seed)
        Model = lgb.LGBMRegressor if task == "reg" else lgb.LGBMClassifier
        extra = dict(objective="multiclass") if task == "mc" else {}
        for n_leaves, depth in STRUCT:
            for n_est in N_EST:
                bst = Model(num_leaves=n_leaves, max_depth=depth, n_estimators=n_est,
                            max_bin=255, verbose=-1, random_state=seed, n_jobs=threads,
                            **extra).fit(Xtr, ytr).booster_
                roots, n_class = tree_roots(bst)
                lgb_raw = np.asarray(bst.predict(Xte, raw_score=True))
                if n_class > 1:
                    lgb_raw = lgb_raw.reshape(len(Xte), n_class)
                f32 = predict_raw(to_f32(roots), Xte, n_class)
                d_l, d_f = decisions(task, lgb_raw), decisions(task, f32)
                rows.append(dict(dataset=ds, depth=depth, n_est=n_est,
                                 d_metric=score(task, yte, f32)["metric"] - score(task, yte, lgb_raw)["metric"],
                                 dec=float((d_l != d_f).mean()) if d_l is not None else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    main(a.cache, a.out, a.seed)
