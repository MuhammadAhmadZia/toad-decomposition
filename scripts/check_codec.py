"""Encode, decode and re-score models under every layout.

For one seed, every benchmark, every structure setting and ensemble size at
255 bins, and four value-coding arms, this script

  * encodes the model under the reference, succinct and hybrid layouts,
  * checks that the encoded size equals the counted size plus a fixed header,
  * decodes it and checks that its predictions equal those of the original
    with thresholds and leaf values held at float32,
  * walks every succinct tree directly through its rank directory,
  * compares with LightGBM's own double-precision predictions,
  * prices the threshold table under the per-value rule of the reference code.

Usage: python scripts/check_codec.py --cache DIR --out FILE [--seed 1]
"""
from __future__ import annotations
import argparse
import copy
import os
import sys
import time

import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from toaddecomp.data import load_all, split                      # noqa: E402
from toaddecomp.experiment import STRUCT, N_EST                   # noqa: E402
from toaddecomp.trees import tree_roots, predict_raw, edited_booster, is_leaf, collect  # noqa: E402
from toaddecomp.coding import apply_coding                        # noqa: E402
from toaddecomp.accounting import layout_bits, threshold_width   # noqa: E402
from toaddecomp import codec                                      # noqa: E402

CODINGS = [("none", 0), ("leaf", 16), ("quant", 8), ("thr", 16)]
N_ROWS, N_DIRECT = 5000, 500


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
                stack.append(n["left_child"])
                stack.append(n["right_child"])
    return roots


def decisions(task, raw):
    if task == "mc":
        return raw.argmax(1)
    if task == "clf":
        return (raw > 0).astype(int)
    return None


def our_threshold_bits(roots):
    _, thr, _ = collect(roots)
    return sum(len(v) * (1 if threshold_width(v)[0] == 1 else 32) for v in thr.values())


def main(cache, out, seed=1, threads=2):
    data = load_all(cache, verbose=False)
    rows, t0 = [], time.time()
    for ds, (task, X, y) in data.items():
        Xtr, Xva, Xte, ytr, yva, yte = split(task, X, y, seed)
        Xte = Xte[:N_ROWS]
        n_feat = Xtr.shape[1]
        Model = lgb.LGBMRegressor if task == "reg" else lgb.LGBMClassifier
        extra = dict(objective="multiclass") if task == "mc" else {}
        for n_leaves, depth in STRUCT:
            for n_est in N_EST:
                bst = Model(num_leaves=n_leaves, max_depth=depth, n_estimators=n_est,
                            max_bin=255, verbose=-1, random_state=seed, n_jobs=threads,
                            **extra).fit(Xtr, ytr).booster_
                roots, n_class = tree_roots(bst)
                _, _, base_leaves = collect(roots)
                quant = (min(base_leaves), max(base_leaves))
                for kind, k in CODINGS:
                    edited = roots if kind == "none" else apply_coding(roots, kind, k)
                    leaf_bits = k if kind == "quant" else 32
                    acct = layout_bits(edited, n_feat, depth, leaf_value_bits=leaf_bits)
                    booster = bst if kind == "none" else edited_booster(bst, edited)
                    lgb_raw = np.asarray(booster.predict(Xte, raw_score=True))
                    if n_class > 1:
                        lgb_raw = lgb_raw.reshape(len(Xte), n_class)
                    f32 = predict_raw(to_f32(edited), Xte, n_class)
                    toad_bits, zero_like, negative = codec.toad_threshold_bits(edited)
                    ours_thr = our_threshold_bits(edited)
                    for layout in codec.LAYOUTS:
                        bits, info = codec.encode_model(
                            edited, n_feat, depth, n_class, layout, leaf_bits=leaf_bits,
                            quant=quant if kind == "quant" else None)
                        dec, _ = codec.decode_model(bits, keep_succinct=layout == "succinct")
                        pred = predict_raw(dec, Xte, n_class)
                        direct_ok = np.nan
                        if layout == "succinct":
                            pd_, walked = codec.succinct_direct_predict(dec, Xte[:N_DIRECT], n_class)
                            direct_ok = float(walked == len(dec) and
                                              np.array_equal(pd_, pred[:N_DIRECT]))
                        d_lgb, d_pred = decisions(task, lgb_raw), decisions(task, pred)
                        rows.append(dict(
                            dataset=ds, task=task, seed=seed, depth=depth, n_est=n_est,
                            coding=kind, k=k, layout=layout, n_trees=len(roots),
                            n_used=len(collect(edited)[0]),
                            marker=info["marker"], ref_width_priced=info["ref_width_priced"],
                            counted_bits=int(acct[layout]),
                            encoded_bits=info["total_bits"] - codec.HEADER_BITS,
                            header_bits=codec.HEADER_BITS,
                            excess_bits=info["total_bits"] - codec.HEADER_BITS - int(acct[layout]),
                            trees_succinct=info["trees_succinct"],
                            identical=float(np.array_equal(pred, f32)),
                            max_abs_vs_f32=float(np.abs(pred - f32).max()),
                            direct_ok=direct_ok,
                            max_abs_vs_lightgbm=float(np.abs(pred - lgb_raw).max()),
                            decisions_vs_lightgbm=(float((d_lgb != d_pred).mean())
                                                   if d_lgb is not None else np.nan),
                            thr_bits_ours=ours_thr, thr_bits_toad_rule=toad_bits,
                            thr_zero_like=zero_like, thr_negative=negative))
            print(f"{ds:22s} depth {depth} done  ({time.time() - t0:.0f} s)", flush=True)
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
