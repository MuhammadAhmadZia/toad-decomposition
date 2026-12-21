"""Parsing, traversal and size statistics for LightGBM tree ensembles.

A model edited after fitting (clustered thresholds, clustered or quantised
leaves) is scored by writing the edited values back into LightGBM's own model
text and loading it as a new Booster, so prediction runs in LightGBM itself.
The pure-NumPy predictor is kept as an independent check; the two are compared
in tests/test_predictor.py.
"""
from __future__ import annotations
import re
import numpy as np
import lightgbm as lgb

__all__ = ["is_leaf", "tree_roots", "tree_depth", "count_nodes", "collect",
           "n_internal_leaves", "flatten_tree", "predict_raw", "edited_booster",
           "depth_stats"]


def is_leaf(node) -> bool:
    return "leaf_value" in node and "split_feature" not in node


def tree_roots(booster):
    """Return (list of tree-root dicts, number of trees per boosting round)."""
    d = booster.dump_model()
    return [t["tree_structure"] for t in d["tree_info"]], int(d.get("num_tree_per_iteration", 1))


def tree_depth(node, d: int = 0) -> int:
    if is_leaf(node):
        return d
    return max(tree_depth(node["left_child"], d + 1),
               tree_depth(node["right_child"], d + 1))


def depth_stats(roots):
    """Mean and maximum depth actually reached by the trees of an ensemble."""
    ds = [tree_depth(r) for r in roots]
    return float(np.mean(ds)), int(np.max(ds))


def count_nodes(node) -> int:
    if is_leaf(node):
        return 1
    return 1 + count_nodes(node["left_child"]) + count_nodes(node["right_child"])


def n_internal_leaves(root):
    ni = nl = 0
    stack = [root]
    while stack:
        n = stack.pop()
        if is_leaf(n):
            nl += 1
        else:
            ni += 1
            stack.append(n["left_child"])
            stack.append(n["right_child"])
    return ni, nl


def collect(roots):
    """Distinct used features, thresholds per feature, distinct leaf values.

    Leaf values are de-duplicated at float32 precision, matching the global
    leaf table of the reference layout.
    """
    feats, thr, leaves = set(), {}, set()
    for r in roots:
        stack = [r]
        while stack:
            n = stack.pop()
            if is_leaf(n):
                leaves.add(float(np.float32(n["leaf_value"])))
            else:
                f = n["split_feature"]
                feats.add(f)
                thr.setdefault(f, set()).add(float(n["threshold"]))
                stack.append(n["left_child"])
                stack.append(n["right_child"])
    return feats, thr, leaves


def flatten_tree(root):
    """Dict tree to flat arrays, so traversal can run on all rows at once."""
    feat, thr, left, right, val = [], [], [], [], []

    def add(node):
        i = len(feat)
        feat.append(-1); thr.append(0.0); left.append(-1); right.append(-1); val.append(0.0)
        if is_leaf(node):
            val[i] = float(node["leaf_value"])
            return i
        feat[i] = int(node["split_feature"])
        thr[i] = float(node["threshold"])
        left[i] = add(node["left_child"])
        right[i] = add(node["right_child"])
        return i

    add(root)
    return (np.asarray(feat, np.int64), np.asarray(thr, np.float64),
            np.asarray(left, np.int64), np.asarray(right, np.int64),
            np.asarray(val, np.float64))


def predict_raw(roots, X, n_class: int = 1) -> np.ndarray:
    """Raw scores, shape (n,) or (n, n_class). Independent NumPy check only.

    Valid for numeric splits on data without missing values, which holds for
    every benchmark used here.
    """
    X = np.ascontiguousarray(np.asarray(X, np.float64))
    n = X.shape[0]
    out = np.zeros((n, n_class))
    for t, (feat, thr, left, right, val) in enumerate(flatten_tree(r) for r in roots):
        idx = np.zeros(n, np.int64)
        for _ in range(64):
            active = np.flatnonzero(feat[idx] >= 0)
            if active.size == 0:
                break
            cur = idx[active]
            go_left = X[active, feat[cur]] <= thr[cur]
            idx[active] = np.where(go_left, left[cur], right[cur])
        out[:, t % n_class] += val[idx]
    return out[:, 0] if n_class == 1 else out


def _fmt(v: float) -> str:
    return repr(float(v))


def edited_booster(booster, roots_edited) -> lgb.Booster:
    """Write edited thresholds and leaf values back into the model text.

    The dump gives each internal node its ``split_index`` and each leaf its
    ``leaf_index``, which are the positions of that value in the ``threshold=``
    and ``leaf_value=`` arrays of the same tree in the model text.
    """
    text = booster.model_to_string()
    blocks = re.split(r"(?m)^(?=Tree=\d+$)", text)
    head, trees = blocks[0], blocks[1:]
    tail = ""
    last = trees[-1]
    cut = last.find("end of trees")
    if cut >= 0:
        trees[-1], tail = last[:cut], last[cut:]
    out = [head]
    for block, root in zip(trees, roots_edited):
        thr, lv = {}, {}
        stack = [root]
        while stack:
            n = stack.pop()
            if is_leaf(n):
                lv[int(n.get("leaf_index", 0))] = n["leaf_value"]
            else:
                thr[int(n["split_index"])] = n["threshold"]
                stack.append(n["left_child"])
                stack.append(n["right_child"])
        lines = block.split("\n")
        for i, line in enumerate(lines):
            if line.startswith("threshold=") and thr:
                vals = line[len("threshold="):].split(" ")
                for k, v in thr.items():
                    vals[k] = _fmt(v)
                lines[i] = "threshold=" + " ".join(vals)
            elif line.startswith("leaf_value="):
                vals = line[len("leaf_value="):].split(" ")
                for k, v in lv.items():
                    vals[k] = _fmt(v)
                lines[i] = "leaf_value=" + " ".join(vals)
        out.append("\n".join(lines))
    # the header lists each tree's length in bytes; rewrite it to match
    sizes = " ".join(str(len(b.encode())) for b in out[1:])
    out[0] = re.sub(r"(?m)^tree_sizes=.*$", "tree_sizes=" + sizes, out[0])
    out.append(tail)
    return lgb.Booster(model_str="".join(out))
