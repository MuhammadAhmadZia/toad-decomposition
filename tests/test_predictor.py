"""The scoring of edited models must be right, or every post-hoc quality number
in the paper is wrong. This is the first thing to run after any change.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import lightgbm as lgb
from sklearn.datasets import load_breast_cancer, load_wine, fetch_california_housing
from sklearn.model_selection import train_test_split

from toaddecomp.trees import tree_roots, predict_raw, edited_booster
from toaddecomp.accounting import (bits_width, reference_bits, succinct_bits,
                                   layout_bits)
from toaddecomp.coding import cluster_leaves, quantize_leaves, apply_coding


def _model(depth=4, leaves=16, n_est=60, kind="clf"):
    if kind == "mc":
        X, y = load_wine(return_X_y=True)
        M, kw = lgb.LGBMClassifier, dict(objective="multiclass")
    else:
        X, y = load_breast_cancer(return_X_y=True)
        M, kw = lgb.LGBMClassifier, {}
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)
    m = M(num_leaves=leaves, max_depth=depth, n_estimators=n_est, verbose=-1,
          random_state=1, min_child_samples=5, **kw).fit(Xtr, ytr)
    return m, Xte, yte


def test_numpy_predictor_matches_lightgbm():
    for kind in ("clf", "mc"):
        m, Xte, _ = _model(kind=kind)
        roots, k = tree_roots(m.booster_)
        ref = m.booster_.predict(Xte, raw_score=True)
        err = np.abs(np.asarray(ref).reshape(predict_raw(roots, Xte, k).shape)
                     - predict_raw(roots, Xte, k)).max()
        assert err < 1e-9, f"{kind}: predictor disagrees with LightGBM by {err}"


def test_unedited_rewrite_is_identical():
    for kind in ("clf", "mc"):
        m, Xte, _ = _model(kind=kind)
        roots, _ = tree_roots(m.booster_)
        a = m.booster_.predict(Xte, raw_score=True)
        b = edited_booster(m.booster_, roots).predict(Xte, raw_score=True)
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_edited_booster_matches_numpy_on_every_coding():
    for kind in ("clf", "mc"):
        m, Xte, _ = _model(kind=kind)
        roots, k = tree_roots(m.booster_)
        for coding, kk in [("leaf", 8), ("thr", 4), ("both", 4), ("quant", 8), ("quant", 4)]:
            ed = apply_coding(roots, coding, kk)
            a = np.asarray(edited_booster(m.booster_, ed).predict(Xte, raw_score=True))
            b = predict_raw(ed, Xte, k)
            assert np.abs(a.reshape(b.shape) - b).max() < 1e-9, (kind, coding, kk)


def test_bits_width_matches_reference_helper():
    assert [bits_width(n) for n in (0, 1, 2, 3, 4, 7, 8)] == [1, 1, 2, 2, 3, 3, 4]


def test_layout_bits_agrees_with_single_layout_functions():
    m, _, _ = _model(depth=6, leaves=40)
    roots, _ = tree_roots(m.booster_)
    lb = layout_bits(roots, 30, 6)
    assert lb["reference"] == reference_bits(roots, 30, 6)
    assert lb["succinct"] == succinct_bits(roots, 30)
    assert lb["hybrid"] <= min(lb["reference"], lb["succinct"]) + len(roots)


def test_sixteen_bit_quantization_changes_scores_only_slightly():
    m, Xte, _ = _model()
    roots, _ = tree_roots(m.booster_)
    base = predict_raw(roots, Xte)
    q16 = predict_raw(quantize_leaves(roots, 16), Xte)
    assert np.abs(base - q16).max() < 1e-3


def test_succinct_layout_wins_only_at_depth():
    """Below depth 4 the bitmap costs more than the padding it removes."""
    shallow, _, _ = _model(depth=2, leaves=4)
    deep, _, _ = _model(depth=8, leaves=256, n_est=120)
    rs, _ = tree_roots(shallow.booster_)
    rd, _ = tree_roots(deep.booster_)
    assert reference_bits(rs, 30, 2) / succinct_bits(rs, 30) < 1.0
    assert reference_bits(rd, 30, 8) / succinct_bits(rd, 30) > 1.2


def test_leaf_clustering_reduces_size():
    m, _, _ = _model()
    roots, _ = tree_roots(m.booster_)
    assert reference_bits(cluster_leaves(roots, 8), 30, 4) < reference_bits(roots, 30, 4)
