"""Bit-exact encoder and decoder for the layouts priced in accounting.py.

accounting.py counts bits. This module writes those bits out, reads them back
and rebuilds the ensemble, so that three things can be checked rather than
assumed:

1. the encoded size equals the counted size, apart from a fixed model header;
2. the decoded ensemble gives the same predictions as the original with its
   thresholds and leaf values held at the stored precision;
3. a succinct tree can be traversed directly from its bits, through the rank
   directory that its rank-support budget pays for.

Layout of one encoded model, in order:

    header | feature map | threshold table | leaf table | tree 1 | tree 2 | ...

The header is the only part that accounting.py does not count. Everything else
uses exactly the widths of accounting.py. Within a tree the payload arrays are
stored as whole arrays (all feature references, then all threshold indices),
which leaves the bit count unchanged and lets them be read without a per-node
loop.

Reference tree: (2^D - 1) feature slots of b(F_u - 1) bits in heap order, then
2^D leaf slots of b(|V| - 1) bits, then one threshold index per real internal
node. A leaf above depth D is marked by the reserved feature code F_u in its
slot, and its leaf reference sits in the leaf slot of its leftmost depth-D
descendant. That reserved code only fits in b(F_u - 1) bits when F_u is not a
power of two; otherwise the decodable encoding needs one more bit per feature
slot (``reference_feature_width``). Herrmann et al. hold the marker in memory as
feature id 255 and do not price it.

Succinct tree: a level-order bitmap of two bits per node (11 internal, 00 leaf),
then a rank area of ceil(2N(1 + rho)) - 2N bits that holds sampled rank counts,
then leaf references, feature references and threshold indices in level order.
The children of node i are the nodes numbered rank1(2i) + 1 and rank1(2i+1) + 1,
where rank1(p) counts the ones before position p.

Hybrid: one selector bit per tree, then whichever encoding is smaller.
"""
from __future__ import annotations
import math
from collections import deque
import numpy as np

from .accounting import bits_width, threshold_width, RANK_OVERHEAD_DEFAULT
from .trees import collect, is_leaf

__all__ = ["HEADER_BITS", "encode_model", "decode_model", "reference_feature_width",
           "succinct_direct_predict", "toad_threshold_bits"]

HEADER_FIELDS = (("n_input", 16), ("n_used", 16), ("n_trees", 24), ("n_class", 8),
                 ("depth", 8), ("n_leaf_values", 24), ("max_thr", 16), ("leaf_bits", 8),
                 ("rank_permille", 16), ("layout", 2), ("marker", 1))
HEADER_BITS = sum(w for _, w in HEADER_FIELDS)
LAYOUTS = ("reference", "succinct", "hybrid")
W_BOOL, W_FLOAT32 = 0, 5          # 3-bit width codes for 1-bit and 32-bit thresholds


# ---------------------------------------------------------------- bit packing
def _bits(vals, widths) -> np.ndarray:
    """Unsigned integers to bits, most significant bit first."""
    vals = np.asarray(vals, dtype=np.int64).ravel()
    widths = np.broadcast_to(np.asarray(widths, dtype=np.int64), vals.shape)
    if vals.size == 0:
        return np.zeros(0, np.uint8)
    if (vals < 0).any() or (vals >= (np.int64(1) << widths)).any():
        raise ValueError("value does not fit its width")
    mw = int(widths.max())
    m = (vals[:, None] >> np.arange(mw - 1, -1, -1, dtype=np.int64)[None, :]) & 1
    keep = np.arange(mw)[None, :] >= (mw - widths[:, None])
    return m[keep].astype(np.uint8)


def _f32_bits(values) -> np.ndarray:
    u = np.asarray(values, np.float64).astype(np.float32).view(np.uint32).astype(np.int64)
    return _bits(u, 32)


class _Reader:
    def __init__(self, bits: np.ndarray):
        self.b, self.p = bits, 0

    def take(self, n: int) -> np.ndarray:
        out = self.b[self.p:self.p + n]
        if len(out) != n:
            raise ValueError("read past the end of the encoding")
        self.p += n
        return out

    def ints(self, widths) -> np.ndarray:
        widths = np.asarray(widths, dtype=np.int64).ravel()
        if widths.size == 0:
            return np.zeros(0, np.int64)
        seg = self.take(int(widths.sum())).astype(np.int64)
        owner = np.repeat(np.arange(widths.size), widths)
        ends = np.cumsum(widths)
        shift = ends[owner] - 1 - np.arange(seg.size)
        return np.bincount(owner, weights=seg * np.exp2(shift),
                           minlength=widths.size).astype(np.int64)

    def f32(self, n: int) -> np.ndarray:
        return self.ints(np.full(n, 32)).astype(np.uint32).view(np.float32).astype(np.float64)


# ------------------------------------------------------------ shared tables
class _Model:
    """Tables shared by every tree, built once per ensemble."""

    def __init__(self, roots, n_input, leaf_bits=32, quant=None):
        feats, thr, leaves = collect(roots)
        self.feats = sorted(feats)
        self.fpos = {f: i for i, f in enumerate(self.feats)}
        self.thr = {f: sorted(thr[f]) for f in self.feats}
        self.tidx = {f: {t: i for i, t in enumerate(self.thr[f])} for f in self.feats}
        self.is_bool = {f: threshold_width(self.thr[f])[0] == 1 for f in self.feats}
        self.V = sorted(leaves)                       # float32-rounded leaf values
        self.vpos = {v: i for i, v in enumerate(self.V)}
        self.n_input, self.n_used = int(n_input), len(self.feats)
        self.max_thr = max((len(v) for v in self.thr.values()), default=1)
        self.leaf_bits, self.quant = int(leaf_bits), quant
        self.wl = bits_width(len(self.V) - 1)
        self.wf = bits_width(self.n_used - 1)

    def idx_width(self, f):
        return bits_width(max(len(self.thr[f]) - 1, 1))

    def shared_bits(self) -> np.ndarray:
        cols = [[W_BOOL if self.is_bool[f] else W_FLOAT32 for f in self.feats],
                [0 if self.is_bool[f] else 1 for f in self.feats],
                self.feats, [len(self.thr[f]) for f in self.feats]]
        widths = [3, 1, bits_width(self.n_input - 1), bits_width(self.max_thr)]
        fmap = _bits(np.column_stack(cols).ravel() if self.feats else [],
                     np.tile(widths, len(self.feats)))
        table = []
        for f in self.feats:
            if self.is_bool[f]:
                table.append(_bits([int(t) for t in self.thr[f]], 1))
            else:
                table.append(_f32_bits(self.thr[f]))
        if self.leaf_bits == 32:
            leaf = _f32_bits(self.V)
        else:
            lo, hi = self.quant
            levels = 2 ** self.leaf_bits - 1
            codes = np.rint((np.asarray(self.V) - lo) / (hi - lo) * levels).astype(np.int64) \
                if hi > lo else np.zeros(len(self.V), np.int64)
            back = np.float32(lo + codes * (hi - lo) / levels).astype(np.float64)
            if not np.array_equal(back, np.asarray(self.V)):
                raise ValueError("quantised leaf values are not reproduced by their codes")
            leaf = np.concatenate([_f32_bits([lo, hi]), _bits(codes, self.leaf_bits)])
        return np.concatenate([fmap, *table, leaf])


def _check_split(node):
    if node.get("decision_type", "<=") != "<=":
        raise ValueError("only numeric <= splits are supported")


# ----------------------------------------------------------- tree encoders
def _depth_of(h: int) -> int:
    return int(math.floor(math.log2(h + 1)))


def _has_shallow_leaf(roots, D) -> bool:
    for r in roots:
        q = deque([(r, 0)])
        while q:
            n, d = q.popleft()
            if is_leaf(n):
                if d < D:
                    return True
            else:
                q.append((n["left_child"], d + 1))
                q.append((n["right_child"], d + 1))
    return False


def reference_feature_width(M: _Model, marker: bool) -> tuple[int, bool]:
    """Width of a reference feature slot, and whether it equals the priced width."""
    if not marker or M.n_used <= (1 << M.wf) - 1:
        return M.wf, True
    return bits_width(M.n_used), False


def _ref_tree(root, M: _Model, D: int, wf: int) -> np.ndarray:
    nslot, nleaf = 2 ** D - 1, 2 ** D
    fslot = np.zeros(nslot, np.int64)
    lslot = np.zeros(nleaf, np.int64)
    idx_v, idx_w = [], []
    q = deque([(root, 0)])
    while q:                                   # heap order = level order
        n, h = q.popleft()
        if is_leaf(n):
            v = M.vpos[float(np.float32(n["leaf_value"]))]
            if h >= nslot:
                lslot[h - nslot] = v
            else:
                fslot[h] = M.n_used            # reserved leaf code
                k = D - _depth_of(h)
                lslot[(2 ** k) * (h + 1) - 1 - nslot] = v
        else:
            _check_split(n)
            if h >= nslot:
                raise ValueError("tree deeper than the configured depth")
            f = n["split_feature"]
            fslot[h] = M.fpos[f]
            idx_v.append(M.tidx[f][float(n["threshold"])])
            idx_w.append(M.idx_width(f))
            q.append((n["left_child"], 2 * h + 1))
            q.append((n["right_child"], 2 * h + 2))
    return np.concatenate([_bits(fslot, wf), _bits(lslot, M.wl), _bits(idx_v, idx_w)])


def _rank_layout(n_bitmap: int, rank_bits: int):
    w = bits_width(n_bitmap)
    s = rank_bits // w
    block = math.ceil(n_bitmap / (s + 1)) if s > 0 else max(n_bitmap, 1)
    return w, s, block


def _succ_tree(root, M: _Model, rho: float) -> np.ndarray:
    order, q = [], deque([root])
    while q:
        n = q.popleft()
        order.append(n)
        if not is_leaf(n):
            _check_split(n)
            q.append(n["left_child"])
            q.append(n["right_child"])
    internal = [n for n in order if not is_leaf(n)]
    leaves = [n for n in order if is_leaf(n)]
    bitmap = np.repeat(np.array([0 if is_leaf(n) else 1 for n in order], np.uint8), 2)
    nb = bitmap.size
    rank_bits = int(math.ceil(nb * (1 + rho))) - nb
    w, s, block = _rank_layout(nb, rank_bits)
    csum = np.concatenate([[0], np.cumsum(bitmap)])
    samples = [int(csum[min((j + 1) * block, nb)]) for j in range(s)]
    rank_area = np.concatenate([_bits(samples, w), np.zeros(rank_bits - s * w, np.uint8)])
    return np.concatenate([
        bitmap, rank_area,
        _bits([M.vpos[float(np.float32(n["leaf_value"]))] for n in leaves], M.wl),
        _bits([M.fpos[n["split_feature"]] for n in internal], M.wf),
        _bits([M.tidx[n["split_feature"]][float(n["threshold"])] for n in internal],
              [M.idx_width(n["split_feature"]) for n in internal])])


# ------------------------------------------------------------- whole model
def encode_model(roots, n_input, depth, n_class=1, layout="hybrid",
                 rho=RANK_OVERHEAD_DEFAULT, leaf_bits=32, quant=None):
    """Encode an ensemble. Returns (bits, info).

    info holds the header size, the tree and shared bit counts, whether the
    reference feature slots could keep their priced width, and, for the
    hybrid layout, how many trees chose each encoding.
    """
    M = _Model(roots, n_input, leaf_bits, quant)
    marker = _has_shallow_leaf(roots, depth)
    wf_ref, priced = reference_feature_width(M, marker)
    shared = M.shared_bits()
    trees, n_succ = [], 0
    for r in roots:
        if layout == "reference":
            trees.append(_ref_tree(r, M, depth, wf_ref))
        elif layout == "succinct":
            trees.append(_succ_tree(r, M, rho))
        else:
            a, b = _ref_tree(r, M, depth, wf_ref), _succ_tree(r, M, rho)
            pick_succ = b.size < a.size
            n_succ += pick_succ
            trees.append(np.concatenate([[np.uint8(pick_succ)], b if pick_succ else a]))
    head = dict(n_input=M.n_input, n_used=M.n_used, n_trees=len(roots), n_class=n_class,
                depth=depth, n_leaf_values=len(M.V), max_thr=M.max_thr,
                leaf_bits=leaf_bits, rank_permille=int(round(rho * 1000)),
                layout=LAYOUTS.index(layout), marker=int(marker))
    header = np.concatenate([_bits([head[k]], w) for k, w in HEADER_FIELDS])
    bits = np.concatenate([header, shared, *trees])
    info = dict(header_bits=HEADER_BITS, shared_bits=int(shared.size),
                tree_bits=int(sum(t.size for t in trees)), total_bits=int(bits.size),
                ref_width_priced=priced, marker=marker, trees_succinct=int(n_succ))
    return bits, info


def _read_ref_tree(R: _Reader, M, D, wf, marker, feats, thr):
    nslot, nleaf = 2 ** D - 1, 2 ** D
    fslot, lslot = R.ints(np.full(nslot, wf)), R.ints(np.full(nleaf, M["wl"]))
    kind = np.zeros(nslot + nleaf, np.int8)         # 0 none, 1 internal, 2 leaf
    kind[0] = 1 if nslot > 0 else 2
    for h in range(nslot):
        if kind[h] == 0:
            continue
        if marker and fslot[h] == M["n_used"]:
            kind[h] = 2
        else:
            kind[h] = 1
            kind[2 * h + 1] = kind[2 * h + 2] = 1
    for h in range(nslot, nslot + nleaf):
        if kind[h]:
            kind[h] = 2
    internal = [h for h in range(nslot) if kind[h] == 1]
    widths = [bits_width(max(len(thr[feats[fslot[h]]]) - 1, 1)) for h in internal]
    idx = dict(zip(internal, R.ints(widths)))
    V = M["V"]

    def build(h):
        if kind[h] == 2:
            if h >= nslot:
                return {"leaf_value": V[lslot[h - nslot]]}
            k = D - _depth_of(h)
            return {"leaf_value": V[lslot[(2 ** k) * (h + 1) - 1 - nslot]]}
        f = feats[fslot[h]]
        return {"split_feature": f, "threshold": thr[f][idx[h]], "decision_type": "<=",
                "left_child": build(2 * h + 1), "right_child": build(2 * h + 2)}
    return build(0)


def _read_succ_tree(R: _Reader, M, rho, feats, thr, keep_bits=False):
    bm, pending, i = [], 1, 0
    while i < pending:
        a, b = R.take(2)
        bm += [a, b]
        pending += int(a) + int(b)
        i += 1
    bitmap = np.array(bm, np.uint8)
    nb = bitmap.size
    rank_bits = int(math.ceil(nb * (1 + rho))) - nb
    w, s, block = _rank_layout(nb, rank_bits)
    samples = R.ints(np.full(s, w))
    R.take(rank_bits - s * w)
    rank = _RankDir(bitmap, samples, block)
    rank.verify()
    n = nb // 2
    is_int = bitmap[0::2] == 1
    n_int = int(is_int.sum())
    leaf_ref = R.ints(np.full(n - n_int, M["wl"]))
    fref = R.ints(np.full(n_int, M["wf"]))
    fs = [feats[j] for j in fref]
    tix = R.ints([bits_width(max(len(thr[f]) - 1, 1)) for f in fs])
    V = M["V"]

    def build(node):
        ob = rank.before(2 * node)
        if not is_int[node]:
            return {"leaf_value": V[leaf_ref[node - ob // 2]]}
        k = ob // 2
        f = fs[k]
        return {"split_feature": f, "threshold": thr[f][tix[k]], "decision_type": "<=",
                "left_child": build(ob + 1), "right_child": build(rank.before(2 * node + 1) + 1)}
    tree = build(0)
    if keep_bits:
        tree["_succinct"] = dict(rank=rank, is_int=is_int, leaf=np.asarray(V)[leaf_ref],
                                 feat=np.asarray(fs, np.int64),
                                 thr=np.array([thr[f][t] for f, t in zip(fs, tix)]))
    return tree


class _RankDir:
    """rank1 through stored samples plus a popcount inside one block."""

    def __init__(self, bitmap, samples, block):
        self.b, self.s, self.block = bitmap, np.asarray(samples, np.int64), block
        in_block = np.zeros(bitmap.size + 1, np.int64)
        for start in range(0, bitmap.size, block):       # popcount within each block
            seg = bitmap[start:start + block].astype(np.int64)
            in_block[start + 1:start + 1 + seg.size] = np.cumsum(seg)
        self.local = in_block

    def before(self, p):
        p = np.asarray(p, np.int64)
        q = p // self.block
        base = np.where(q > 0, np.concatenate([[0], self.s])[np.minimum(q, self.s.size)], 0)
        at_start = (p % self.block) == 0
        local = np.where(at_start, 0, self.local[np.where(at_start, 0, p)])
        out = base + local
        return int(out) if out.ndim == 0 else out

    def verify(self):
        truth = np.concatenate([[0], np.cumsum(self.b.astype(np.int64))])[:-1]
        got = self.before(np.arange(self.b.size))
        if not np.array_equal(got, truth):
            raise ValueError("rank directory does not reproduce rank1")


def decode_model(bits, rho=None, keep_succinct=False):
    """Read an encoded model back into tree dictionaries. Returns (roots, header)."""
    R = _Reader(np.asarray(bits, np.uint8))
    head = {k: int(R.ints([w])[0]) for k, w in HEADER_FIELDS}
    rho = head["rank_permille"] / 1000 if rho is None else rho
    nu = head["n_used"]
    fmap = R.ints(np.tile([3, 1, bits_width(head["n_input"] - 1),
                           bits_width(head["max_thr"])], nu)).reshape(nu, 4) if nu else \
        np.zeros((0, 4), np.int64)
    feats = [int(x) for x in fmap[:, 2]]
    thr = {}
    for (wcode, _flag, f, cnt) in fmap:
        thr[int(f)] = (R.ints(np.ones(cnt)).astype(np.float64).tolist() if wcode == W_BOOL
                       else R.f32(int(cnt)).tolist())
    nv, lb = head["n_leaf_values"], head["leaf_bits"]
    if lb == 32:
        V = R.f32(nv)
    else:
        lo, hi = R.f32(2)
        levels = 2 ** lb - 1
        V = np.float32(lo + R.ints(np.full(nv, lb)) * (hi - lo) / levels).astype(np.float64)
    M = dict(V=V.tolist(), n_used=nu, wl=bits_width(nv - 1), wf=bits_width(nu - 1))
    marker = bool(head["marker"])
    wf_ref = M["wf"] if (not marker or nu <= (1 << M["wf"]) - 1) else bits_width(nu)
    layout, D = LAYOUTS[head["layout"]], head["depth"]
    roots = []
    for _ in range(head["n_trees"]):
        use_succ = layout == "succinct" or (layout == "hybrid" and int(R.take(1)[0]) == 1)
        if use_succ:
            roots.append(_read_succ_tree(R, M, rho, feats, thr, keep_succinct))
        else:
            roots.append(_read_ref_tree(R, M, D, wf_ref, marker, feats, thr))
    if R.p != len(R.b):
        raise ValueError("unread bits left at the end of the encoding")
    return roots, head


def succinct_direct_predict(roots, X, n_class=1):
    """Predict by walking each succinct tree through its rank directory.

    Only trees decoded with keep_succinct=True are walked this way; any other
    tree (a hybrid's reference trees) is skipped, and the count of walked trees
    is returned with the scores.
    """
    X = np.asarray(X, np.float64)
    out = np.zeros((X.shape[0], n_class))
    walked = 0
    for t, r in enumerate(roots):
        s = r.get("_succinct")
        if s is None:
            continue
        walked += 1
        node = np.zeros(X.shape[0], np.int64)
        for _ in range(64):
            internal = s["is_int"][node]
            if not internal.any():
                break
            act = np.flatnonzero(internal)
            nd = node[act]
            k = s["rank"].before(2 * nd) // 2
            left = X[act, s["feat"][k]] <= s["thr"][k]
            nxt = np.where(left, s["rank"].before(2 * nd), s["rank"].before(2 * nd + 1)) + 1
            node[act] = nxt
        ob = s["rank"].before(2 * node)
        out[:, t % n_class] += s["leaf"][node - ob // 2]
    return (out[:, 0] if n_class == 1 else out), walked


def toad_threshold_bits(roots):
    """Threshold-table bits under the per-value rule in the reference source.

    Their CalcMemoryAtTheEnd charges one bit to any threshold equal to 0 or 1 or
    not above 1e-34, which also catches negative values, and 32 bits otherwise.
    Returns (bits_under_that_rule, n_zero_like, n_negative).
    """
    _, thr, _ = collect(roots)
    bits = zero_like = negative = 0
    for vals in thr.values():
        for t in vals:
            if t != 0.0 and t != 1.0 and t > 1e-34:
                bits += 32
            else:
                bits += 1
                if t < 0:
                    negative += 1
                else:
                    zero_like += 1
    return bits, zero_like, negative
