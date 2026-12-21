"""The grid. Every (dataset, seed) cell is checkpointed, so a run resumes.

Version 2 changes against the conference version:
  * a validation part, used only to choose models; quality is reported on test;
  * the hybrid layout, priced tree by tree;
  * the depth each tree actually reaches, and the number of trees and nodes;
  * multiclass benchmarks;
  * edited models are scored by LightGBM itself (see trees.edited_booster), and
    for each edit the largest change in raw score and the share of changed
    class decisions against the unedited model are kept.
"""
from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd
import lightgbm as lgb

from .accounting import layout_bits, dense_bits, padding_ratio, kb
from .coding import apply_coding
from .data import split
from .metrics import score
from .trees import tree_roots, depth_stats, count_nodes, edited_booster, collect

__all__ = ["STRUCT", "N_EST", "MAX_BIN", "CODING_CFGS", "CB_DEPTH", "CB_ITERS",
           "run_lightgbm_cell", "run_catboost_cell", "GRID_VERSION"]

GRID_VERSION = "v2"

# (num_leaves, max_depth). Depth runs 1..8 so the settings used by
# Herrmann et al. (1, 2, 4, 8) are all covered.
STRUCT = [(2, 1), (4, 2), (8, 3), (16, 4), (32, 5), (64, 6), (128, 7), (256, 8)]
N_EST = [10, 30, 60, 120]
MAX_BIN = [255, 63, 15]

# post-hoc value coding, applied to the full-bin models only
CODING_CFGS = ([("leaf", k) for k in (256, 64, 16, 8, 4)] +
               [("thr", k) for k in (16, 8, 4)] +
               [("quant", b) for b in (16, 8, 4)])

THREADS = int(os.environ.get("TOAD_THREADS", "2"))

CB_DEPTH = [1, 2, 3, 4, 5, 6]
CB_ITERS = [10, 30, 60, 120]


def _raw(booster, X, n_class):
    r = booster.predict(X, raw_score=True)
    return np.asarray(r).reshape(len(X), n_class) if n_class > 1 else np.asarray(r)


def _decisions(task, raw):
    if task == "mc":
        return raw.argmax(1)
    if task == "clf":
        return (raw > 0).astype(int)
    return None


def _size_row(roots, n_feat, depth, leaf_bits=32):
    lb = layout_bits(roots, n_feat, depth, leaf_value_bits=leaf_bits)
    mean_d, max_d = depth_stats(roots)
    _, thr, leaves = collect(roots)
    return dict(reference_kb=kb(lb["reference"]), succinct_kb=kb(lb["succinct"]),
                hybrid_kb=kb(lb["hybrid"]), hybrid_model_kb=kb(lb["hybrid_model"]),
                padding=padding_ratio(roots, depth),
                fp32_kb=kb(dense_bits(roots, 128)), fp16_kb=kb(dense_bits(roots, 64)),
                n_trees=len(roots), n_nodes=sum(count_nodes(r) for r in roots),
                mean_depth=mean_d, max_depth_reached=max_d,
                n_leaf_values=len(leaves),
                n_thresholds=sum(len(v) for v in thr.values()))


def run_lightgbm_cell(ds, task, X, y, seed, ckpt_dir):
    """One dataset and one seed: every structure, ensemble size, bin count and
    value-coding arm. Returns a DataFrame and writes it to the checkpoint."""
    path = os.path.join(ckpt_dir, f"lgb_{ds}_s{seed}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    rows = []
    Xtr, Xva, Xte, ytr, yva, yte = split(task, X, y, seed)
    n_feat = Xtr.shape[1]
    if task == "mc":
        Model, extra = lgb.LGBMClassifier, dict(objective="multiclass")
    elif task == "clf":
        Model, extra = lgb.LGBMClassifier, {}
    else:
        Model, extra = lgb.LGBMRegressor, {}

    for n_leaves, depth in STRUCT:
        for n_est in N_EST:
            for max_bin in MAX_BIN:
                m = Model(num_leaves=n_leaves, max_depth=depth, n_estimators=n_est,
                          max_bin=max_bin, verbose=-1, random_state=seed, n_jobs=THREADS,
                          **extra).fit(Xtr, ytr)
                bst = m.booster_
                roots, n_class = tree_roots(bst)
                raw_va, raw_te = _raw(bst, Xva, n_class), _raw(bst, Xte, n_class)
                sv, st = score(task, yva, raw_va), score(task, yte, raw_te)
                key = f"nl{n_leaves}_d{depth}_n{n_est}"
                rows.append(dict(dataset=ds, task=task, seed=seed, arm="lgb", coding="none",
                                 k=0, depth=depth, n_est=n_est, max_bin=max_bin,
                                 config=f"{key}_b{max_bin}", base=f"{key}_b{max_bin}",
                                 metric_val=sv["metric"], **st,
                                 max_raw_change=0.0, decisions_changed=0.0,
                                 **_size_row(roots, n_feat, depth)))
                if max_bin != 255:
                    continue
                dec_base = _decisions(task, raw_te)
                for kind, k in CODING_CFGS:
                    edited = apply_coding(roots, kind, k)
                    eb = edited_booster(bst, edited)
                    e_va, e_te = _raw(eb, Xva, n_class), _raw(eb, Xte, n_class)
                    ev, et = score(task, yva, e_va), score(task, yte, e_te)
                    dec = _decisions(task, e_te)
                    leaf_bits = k if kind == "quant" else 32
                    rows.append(dict(dataset=ds, task=task, seed=seed, arm=f"lgb+{kind}",
                                     coding=kind, k=k, depth=depth, n_est=n_est, max_bin=255,
                                     config=f"{key}_{kind}{k}", base=f"{key}_b255",
                                     metric_val=ev["metric"], **et,
                                     max_raw_change=float(np.abs(e_te - raw_te).max()),
                                     decisions_changed=(float((dec != dec_base).mean())
                                                        if dec is not None else np.nan),
                                     **_size_row(edited, n_feat, depth, leaf_bits)))
    part = pd.DataFrame(rows)
    part.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return part


def catboost_bits(cb_json, n_input_features, oblivious=False, leaf_value_bits=32):
    """Oblivious trees are complete by construction, so no padding is charged.

    ``oblivious=True`` additionally exploits level sharing: one (feature,
    threshold) pair per level rather than per node. For multiclass models each
    leaf holds one value per class, so leaf references are charged per class.
    """
    from .accounting import bits_width, threshold_width
    trees = cb_json.get("oblivious_trees", [])
    feats, thr, leaves, depths = set(), {}, set(), []
    n_dim = 1
    for t in trees:
        splits = t.get("splits", [])
        depths.append(len(splits))
        for s in splits:
            f = s.get("float_feature_index")
            if f is None:
                continue
            feats.add(f)
            thr.setdefault(f, set()).add(float(s["border"]))
        lv = t.get("leaf_values", [])
        n_dim = max(1, len(lv) // (2 ** len(splits))) if splits else max(1, len(lv))
        for v in lv:
            leaves.add(float(np.float32(v)))

    n_feat, n_leaf_vals = len(feats), len(leaves)
    max_thr = max((len(v) for v in thr.values()), default=1)
    mapping = n_feat * (4 + bits_width(n_input_features - 1) + bits_width(max_thr))
    thr_table = sum(len(thr[f]) * (1 if threshold_width(thr[f])[0] == 1 else 32)
                    for f in feats)
    leaf_table = n_leaf_vals * leaf_value_bits + (64 if leaf_value_bits < 32 else 0)

    leaf_ref, feat_ref = bits_width(n_leaf_vals - 1), bits_width(n_feat - 1)
    tree_bits = 0
    for d in depths:
        if oblivious:
            tree_bits += d * (feat_ref + bits_width(max_thr)) + (2 ** d) * n_dim * leaf_ref
        else:
            tree_bits += leaf_ref * (2 ** d) * n_dim + feat_ref * (2 ** d - 1)
            tree_bits += (2 ** d - 1) * bits_width(max_thr)
    return mapping + thr_table + leaf_table + tree_bits, n_dim


def run_catboost_cell(ds, task, X, y, seed, ckpt_dir):
    from catboost import CatBoostClassifier, CatBoostRegressor
    path = os.path.join(ckpt_dir, f"cb_{ds}_s{seed}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    rows = []
    Xtr, Xva, Xte, ytr, yva, yte = split(task, X, y, seed)
    n_feat = Xtr.shape[1]
    for depth in CB_DEPTH:
        for n_iter in CB_ITERS:
            kw = dict(depth=depth, iterations=n_iter, verbose=0, random_seed=seed,
                      allow_writing_files=False, thread_count=THREADS)
            if task == "mc":
                m = CatBoostClassifier(loss_function="MultiClass", **kw).fit(Xtr, ytr)
            elif task == "clf":
                m = CatBoostClassifier(**kw).fit(Xtr, ytr)
            else:
                m = CatBoostRegressor(**kw).fit(Xtr, ytr)
            tmp = os.path.join(ckpt_dir, f"_cb_tmp_{ds}_{seed}.json")
            m.save_model(tmp, format="json")
            with open(tmp) as fh:
                cbj = json.load(fh)
            os.remove(tmp)

            def sc(Xp, yp):
                if task == "mc":
                    return score(task, yp, m.predict(Xp, prediction_type="RawFormulaVal"))
                if task == "clf":
                    return score(task, yp, m.predict(Xp, prediction_type="RawFormulaVal"))
                return score(task, yp, m.predict(Xp))
            sv, st = sc(Xva, yva), sc(Xte, yte)

            n_int = sum(2 ** len(t.get("splits", [])) - 1 for t in cbj.get("oblivious_trees", []))
            n_leaf = sum(2 ** len(t.get("splits", [])) for t in cbj.get("oblivious_trees", []))
            for arm, obl in [("catboost", False), ("catboost_oblivious", True)]:
                bits, n_dim = catboost_bits(cbj, n_feat, obl)
                # dense fp32 baseline: 128 bits per node, plus 32 bits per extra
                # class value stored in a multiclass leaf
                fp32_bits = (n_int + n_leaf) * 128 + n_leaf * (n_dim - 1) * 32
                rows.append(dict(dataset=ds, task=task, seed=seed, arm=arm, coding="none", k=0,
                                 depth=depth, n_est=n_iter, max_bin=254,
                                 config=f"d{depth}_i{n_iter}", base=f"d{depth}_i{n_iter}",
                                 metric_val=sv["metric"], **st,
                                 reference_kb=kb(bits), succinct_kb=kb(bits),
                                 hybrid_kb=kb(bits), hybrid_model_kb=kb(bits), padding=1.0,
                                 fp32_kb=kb(fp32_bits), fp16_kb=kb(fp32_bits / 2),
                                 n_trees=len(cbj.get("oblivious_trees", [])),
                                 n_nodes=n_int + n_leaf, mean_depth=float(depth),
                                 max_depth_reached=depth))
    part = pd.DataFrame(rows)
    part.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return part
