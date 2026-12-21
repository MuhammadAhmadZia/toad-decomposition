"""Round trip through the bit-level encoder for every layout.

Run alone: python tests/test_codec.py
"""
import os, sys
import numpy as np
import lightgbm as lgb
from sklearn.datasets import make_classification

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from toaddecomp import codec                                   # noqa: E402
from toaddecomp.accounting import layout_bits                  # noqa: E402
from toaddecomp.trees import tree_roots, predict_raw, collect  # noqa: E402
from toaddecomp.coding import apply_coding                     # noqa: E402


def _model(depth, n_features=6):
    X, y = make_classification(n_samples=600, n_features=n_features, random_state=0)
    bst = lgb.LGBMClassifier(num_leaves=2 ** depth, max_depth=depth, n_estimators=12,
                             verbose=-1, random_state=0).fit(X, y).booster_
    return X, tree_roots(bst)[0]


def _f32(roots):
    import copy
    roots = copy.deepcopy(roots)
    for r in roots:
        st = [r]
        while st:
            n = st.pop()
            if "split_feature" in n:
                n["threshold"] = float(np.float32(n["threshold"]))
                st += [n["left_child"], n["right_child"]]
            else:
                n["leaf_value"] = float(np.float32(n["leaf_value"]))
    return roots


def test_round_trip_and_size():
    for depth in (2, 5):
        X, roots = _model(depth)
        acct = layout_bits(roots, X.shape[1], depth)
        ref = predict_raw(_f32(roots), X)
        for layout in codec.LAYOUTS:
            bits, info = codec.encode_model(roots, X.shape[1], depth, 1, layout)
            if info["ref_width_priced"] or layout == "succinct":
                assert info["total_bits"] - codec.HEADER_BITS == acct[layout]
            dec, _ = codec.decode_model(bits, keep_succinct=layout == "succinct")
            assert np.array_equal(predict_raw(dec, X), ref)
            if layout == "succinct":
                direct, walked = codec.succinct_direct_predict(dec, X)
                assert walked == len(dec) and np.array_equal(direct, ref)


def test_quantised_leaves():
    X, roots = _model(4)
    _, _, leaves = collect(roots)
    q = apply_coding(roots, "quant", 8)
    bits, info = codec.encode_model(q, X.shape[1], 4, 1, "hybrid", leaf_bits=8,
                                    quant=(min(leaves), max(leaves)))
    dec, _ = codec.decode_model(bits)
    assert np.array_equal(predict_raw(dec, X), predict_raw(_f32(q), X))


if __name__ == "__main__":
    test_round_trip_and_size()
    test_quantised_leaves()
    print("codec tests passed")
