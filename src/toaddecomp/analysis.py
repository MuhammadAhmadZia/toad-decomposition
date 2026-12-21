"""Turning the grid into the numbers that appear in the paper (version 2).

Matched quality. For each dataset, five quality levels are spread between the
25th and 95th percentiles of the validation quality of the plain LightGBM
models. For each seed and level, the smallest model of an arm whose
*validation* quality reaches the level is chosen; its size gives the ratio
against the smallest plain float32 LightGBM model chosen the same way. The
ratios are averaged over the levels within a seed, and the twelve per-seed
values give a mean and a 95% t-interval. Test quality of every chosen model is
kept, to show how well the validation choice holds on unseen data.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["TECHNIQUES", "levels_for", "matched_table", "summarise", "marginal_steps",
           "generalisation_check",
           "depth_table", "coding_table", "budget_tests", "anova_decomposition",
           "cross_learner", "catboost_own", "threshold_cardinality", "envelope"]

BUDGETS = np.array([0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128])

# label, row filter, size column
FULL = lambda d: d.max_bin == 255
TECHNIQUES = [
    ("float16 dense",               lambda d: (d.arm == "lgb") & FULL(d),              "fp16_kb"),
    ("Reference layout",            lambda d: (d.arm == "lgb") & FULL(d),              "reference_kb"),
    ("Succinct layout",             lambda d: (d.arm == "lgb") & FULL(d),              "succinct_kb"),
    ("Hybrid layout",               lambda d: (d.arm == "lgb") & FULL(d),              "hybrid_kb"),
    ("Hybrid layout, bins tuned",   lambda d: d.arm == "lgb",                          "hybrid_kb"),
    ("Reference + leaf clustering", lambda d: d.arm == "lgb+leaf",                     "reference_kb"),
    ("Hybrid + leaf clustering",    lambda d: d.arm == "lgb+leaf",                     "hybrid_kb"),
    ("Hybrid + 16-bit leaves",      lambda d: (d.arm == "lgb+quant") & (d.k == 16),    "hybrid_kb"),
    ("Hybrid + 8-bit leaves",       lambda d: (d.arm == "lgb+quant") & (d.k == 8),     "hybrid_kb"),
    ("Hybrid + threshold clustering", lambda d: d.arm == "lgb+thr",                    "hybrid_kb"),
]
# All techniques except "bins tuned" use the 255-bin models only, because value
# coding is applied to those alone; "bins tuned" shows what F2's bin count adds.

# marginal steps: (label, numerator technique, denominator technique)
STEPS = [
    ("F3: float32 dense -> reference layout", None, "Reference layout"),
    ("F3: reference -> hybrid layout", "Reference layout", "Hybrid layout"),
    ("F4: hybrid -> + leaf clustering", "Hybrid layout", "Hybrid + leaf clustering"),
    ("F4: hybrid -> + 8-bit leaves", "Hybrid layout", "Hybrid + 8-bit leaves"),
    ("F4: hybrid -> + threshold clustering", "Hybrid layout", "Hybrid + threshold clustering"),
    ("F2: 255 bins -> bins tuned", "Hybrid layout", "Hybrid layout, bins tuned"),
]


def levels_for(d: pd.DataFrame, arm="lgb", n=5, lo_q=0.25, hi_q=0.95):
    sub = d[d.arm == arm]
    if arm == "lgb":
        sub = sub[sub.max_bin == 255]
    g = sub.groupby("config").metric_val.mean()
    lo, hi = g.quantile(lo_q), g.quantile(hi_q)
    return np.linspace(lo, hi, n)


def _pick(rows: pd.DataFrame, column: str, level: float):
    ok = rows[rows.metric_val >= level]
    if not len(ok):
        return None
    return ok.loc[ok[column].idxmin()]


def matched_table(grid: pd.DataFrame) -> pd.DataFrame:
    """One row per dataset, seed, level and technique (LightGBM only)."""
    out = []
    lg = grid[grid.arm.str.startswith("lgb")]
    for ds, d in lg.groupby("dataset"):
        lv = levels_for(d)
        for seed, s in d.groupby("seed"):
            base = s[(s.arm == "lgb") & (s.max_bin == 255)]
            for li, level in enumerate(lv):
                b = _pick(base, "fp32_kb", level)
                if b is None:
                    continue
                for label, filt, col in TECHNIQUES:
                    r = _pick(s[filt(s)], col, level)
                    if r is None:
                        continue
                    out.append(dict(dataset=ds, seed=seed, level_index=li, level=level,
                                    technique=label, size_kb=r[col], fp32_ref_kb=b.fp32_kb,
                                    ratio=b.fp32_kb / r[col], config=r.config,
                                    depth=r.depth, mean_depth=r.mean_depth,
                                    max_depth_reached=r.max_depth_reached, k=r.k,
                                    n_est=r.n_est, max_bin=r.max_bin,
                                    test_minus_level=r.metric - level))
    return pd.DataFrame(out)


def _ci(x):
    """Geometric mean and 95% t-interval of positive ratios, on the log scale."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    n = len(x)
    if n < 2:
        return (np.nan, np.nan, np.nan, n)
    lx = np.log(x)
    m, se = lx.mean(), lx.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * se
    return (np.exp(m), np.exp(m - h), np.exp(m + h), n)


def summarise(mt: pd.DataFrame) -> pd.DataFrame:
    """Geometric mean ratio over levels within a seed, then geometric mean and
    95% CI over seeds, all on the log scale."""
    per_seed = (mt.assign(lr=np.log(mt.ratio))
                  .groupby(["dataset", "technique", "seed"]).lr.mean().apply(np.exp)
                  .rename("ratio").reset_index())
    rows = []
    for (ds, tech), g in per_seed.groupby(["dataset", "technique"]):
        m, lo, hi, n = _ci(g.ratio)
        rows.append(dict(dataset=ds, technique=tech, mean=m, lo=lo, hi=hi, n_seeds=n))
    return pd.DataFrame(rows)


def marginal_steps(mt: pd.DataFrame) -> pd.DataFrame:
    """Ratio between successive techniques at the same seed and level."""
    w = mt.pivot_table(index=["dataset", "seed", "level_index"], columns="technique",
                       values="size_kb")
    f32 = mt.groupby(["dataset", "seed", "level_index"]).fp32_ref_kb.first()
    rows = []
    for label, num, den in STEPS:
        a = f32 if num is None else w[num]
        r = (a / w[den]).rename("r").reset_index()
        r["lr"] = np.log(r.r)
        ps = r.groupby(["dataset", "seed"]).lr.mean().apply(np.exp).rename("r").reset_index()
        for ds, g in ps.groupby("dataset"):
            m, lo, hi, n = _ci(g.r)
            rows.append(dict(step=label, dataset=ds, mean=m, lo=lo, hi=hi, n_seeds=n))
    return pd.DataFrame(rows)


def generalisation_check(mt: pd.DataFrame, tol=0.01) -> pd.DataFrame:
    g = mt.groupby("technique").test_minus_level
    return pd.DataFrame(dict(mean_test_minus_level=g.mean(),
                             share_within_tol=g.apply(lambda s: (s >= -tol).mean()),
                             n=g.size()))


def depth_table(grid: pd.DataFrame) -> pd.DataFrame:
    d = grid[grid.arm == "lgb"].copy()
    d["gain_succ"] = d.reference_kb / d.succinct_kb
    d["gain_hyb"] = d.reference_kb / d.hybrid_kb
    d["hyb_vs_best"] = d[["reference_kb", "succinct_kb"]].min(axis=1) / d.hybrid_kb
    d["succ_over"] = 100 * (d.succinct_kb / d.reference_kb - 1)
    d["hyb_over"] = 100 * (d.hybrid_kb / d.reference_kb - 1)
    return (d.groupby("depth")
             .agg(n_models=("gain_succ", "size"),
                  padding=("padding", "mean"),
                  mean_depth_reached=("mean_depth", "mean"),
                  succinct_reduction=("gain_succ", "mean"),
                  succinct_loses_pct=("gain_succ", lambda s: 100 * (s < 1).mean()),
                  hybrid_reduction=("gain_hyb", "mean"),
                  hybrid_vs_best_whole_model=("hyb_vs_best", "mean"),
                  hybrid_loses_pct=("gain_hyb", lambda s: 100 * (s < 1).mean()),
                  succinct_worst_overhead_pct=("succ_over", "max"),
                  hybrid_worst_overhead_pct=("hyb_over", "max")))


def coding_table(grid: pd.DataFrame) -> pd.DataFrame:
    """Each edit against the unedited model it was made from (same seed)."""
    base = grid[(grid.arm == "lgb") & (grid.max_bin == 255)].set_index(["dataset", "seed", "base"])
    ed = grid[grid.arm.isin(["lgb+leaf", "lgb+thr", "lgb+both", "lgb+quant"])]
    j = ed.join(base[["metric", "reference_kb", "hybrid_kb"]], on=["dataset", "seed", "base"],
                rsuffix="_base")
    j["d_metric"] = j.metric - j.metric_base
    j["size_ratio_ref"] = j.reference_kb_base / j.reference_kb
    j["size_ratio_hyb"] = j.hybrid_kb_base / j.hybrid_kb
    return (j.groupby(["dataset", "coding", "k"])
             .agg(mean_d_metric=("d_metric", "mean"), worst_d_metric=("d_metric", "min"),
                  best_d_metric=("d_metric", "max"),
                  decisions_changed_pct=("decisions_changed", lambda s: 100 * s.mean()),
                  max_raw_change=("max_raw_change", "max"),
                  size_ratio_ref=("size_ratio_ref", "mean"),
                  size_ratio_hyb=("size_ratio_hyb", "mean"),
                  n=("d_metric", "size")).reset_index())


def _holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def budget_tests(grid: pd.DataFrame, budgets=(1, 4, 16), column="hybrid_kb") -> pd.DataFrame:
    """At each memory budget and seed, choose by validation the best model of each
    arm that fits, and compare test quality: Wilcoxon signed-rank over seeds,
    Holm correction over datasets and arms within each budget."""
    lg = grid[grid.arm.str.startswith("lgb")]
    rows = []
    for B in budgets:
        for ds, d in lg.groupby("dataset"):
            res = {}
            for arm in ("lgb", "lgb+leaf", "lgb+thr"):
                vals = []
                sub = d[(d.arm == arm) & (d.max_bin == 255)]
                for seed, s in sub.groupby("seed"):
                    fit = s[s[column] <= B]
                    vals.append((seed, fit.loc[fit.metric_val.idxmax()].metric if len(fit) else np.nan))
                res[arm] = pd.Series(dict(vals))
            for arm in ("lgb+leaf", "lgb+thr"):
                diff = (res[arm] - res["lgb"]).dropna()
                if len(diff) < 2 or np.allclose(diff, 0):
                    p = 1.0
                else:
                    p = stats.wilcoxon(diff, zero_method="wilcox").pvalue
                rows.append(dict(budget_kb=B, dataset=ds, arm=arm, n_seeds=len(diff),
                                 mean_diff=diff.mean(), p=p))
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for B, g in out.groupby("budget_kb"):
        out.loc[g.index, "p_holm"] = _holm(g.p.values)
    return out


def anova_decomposition(grid: pd.DataFrame) -> pd.DataFrame:
    """Share of the variation in log2 stored size taken by each factor and by
    the interactions that matter, over the full-bin LightGBM grid (every model
    priced under every layout). Type II sums of squares; the shares depend on
    the ranges the grid covers and are read as a description of this grid."""
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    d = grid[grid.arm.str.startswith("lgb") & (grid.max_bin == 255)].copy()
    d["coding_k"] = np.where(d.coding == "none", "none", d.coding + d.k.astype(int).astype(str))
    long = d.melt(id_vars=["dataset", "seed", "depth", "n_est", "coding_k"],
                  value_vars=["fp32_kb", "reference_kb", "succinct_kb", "hybrid_kb"],
                  var_name="layout", value_name="kb")
    long["y"] = np.log2(long.kb)
    fit = smf.ols("y ~ C(dataset) + C(depth) + C(n_est) + C(coding_k) + C(layout)"
                  " + C(layout):C(coding_k) + C(layout):C(depth) + C(coding_k):C(depth)",
                  data=long).fit()
    a = anova_lm(fit, typ=2)
    a["share_pct"] = 100 * a.sum_sq / a.sum_sq.sum()
    return a[["df", "sum_sq", "share_pct"]]


def cross_learner(grid: pd.DataFrame) -> pd.DataFrame:
    """Best LightGBM model (any arm, hybrid layout) against the best CatBoost
    oblivious model at matched validation quality. Ratio > 1: CatBoost smaller.
    Model selection, not compression."""
    rows = []
    for ds, d in grid.groupby("dataset"):
        lgbm = d[d.arm.isin(["lgb", "lgb+leaf", "lgb+quant"])]
        cb = d[d.arm == "catboost_oblivious"]
        if not len(cb):
            continue
        gl = lgbm[lgbm.arm == "lgb"].groupby("config").metric_val.mean()
        gc = cb.groupby("config").metric_val.mean()
        lo = max(gl.quantile(0.25), gc.quantile(0.25))
        hi = min(gl.quantile(0.95), gc.quantile(0.95))
        if hi <= lo:
            continue
        per_seed = []
        for seed in sorted(d.seed.unique()):
            rs = []
            for level in np.linspace(lo, hi, 5):
                a = _pick(lgbm[lgbm.seed == seed], "hybrid_kb", level)
                b = _pick(cb[cb.seed == seed], "reference_kb", level)
                if a is not None and b is not None:
                    rs.append(np.log(a.hybrid_kb / b.reference_kb))
            if rs:
                per_seed.append(np.exp(np.mean(rs)))
        m, l, h, n = _ci(per_seed)
        rows.append(dict(dataset=ds, lgb_over_cb_mean=m, lo=l, hi=h, n_seeds=n))
    return pd.DataFrame(rows)


def catboost_own(grid: pd.DataFrame) -> pd.DataFrame:
    """CatBoost oblivious layout against CatBoost's own float32 dense baseline."""
    rows = []
    for ds, d in grid[grid.arm == "catboost_oblivious"].groupby("dataset"):
        lv = levels_for(d, arm="catboost_oblivious")
        per_seed = []
        for seed, s in d.groupby("seed"):
            rs = []
            for level in lv:
                a = _pick(s, "fp32_kb", level)
                b = _pick(s, "reference_kb", level)
                if a is not None and b is not None:
                    rs.append(np.log(a.fp32_kb / b.reference_kb))
            if rs:
                per_seed.append(np.exp(np.mean(rs)))
        m, l, h, n = _ci(per_seed)
        rows.append(dict(dataset=ds, mean=m, lo=l, hi=h, n_seeds=n))
    return pd.DataFrame(rows)


def threshold_cardinality(grid: pd.DataFrame) -> pd.DataFrame:
    """Mean change in stored size (reference layout) from threshold clustering,
    by dataset and cluster count."""
    base = grid[(grid.arm == "lgb") & (grid.max_bin == 255)]
    thr = grid[grid.arm == "lgb+thr"].merge(
        base[["dataset", "seed", "base", "reference_kb"]], on=["dataset", "seed", "base"],
        suffixes=("", "_base"))
    thr["size_change_pct"] = 100 * (thr.reference_kb - thr.reference_kb_base) / thr.reference_kb_base
    return thr.groupby(["dataset", "k"]).size_change_pct.mean().unstack()


def envelope(sub: pd.DataFrame, column: str) -> np.ndarray:
    """Best test quality reachable inside each budget, choosing by validation
    within each seed, then averaged over seeds."""
    out = []
    for b in BUDGETS:
        vals = []
        for seed, s in sub.groupby("seed"):
            fit = s[s[column] <= b]
            if len(fit):
                vals.append(fit.loc[fit.metric_val.idxmax()].metric)
        out.append(np.mean(vals) if vals else np.nan)
    return np.array(out)


def sensitivity_table(datasets, seed=1, n_est=60):
    """Refit one model per benchmark and depth (seed 1, 60 trees, 255 bins) and
    price it under varied accounting choices that are modelling decisions:
    the rank-support overhead and the width of float thresholds. Returns the
    mean gain of the succinct layout over the reference layout by depth."""
    import lightgbm as lgb
    from .accounting import layout_bits
    from .data import split
    from .experiment import STRUCT
    from .trees import tree_roots
    settings = [("rank overhead 0%", dict(rank_overhead=0.0)),
                ("rank overhead 25%", dict(rank_overhead=0.25)),
                ("rank overhead 50%", dict(rank_overhead=0.5)),
                ("rank overhead 100%", dict(rank_overhead=1.0)),
                ("float thresholds 16-bit", dict(float_threshold_bits=16))]
    rows = []
    for ds, (task, X, y) in datasets.items():
        Xtr, Xva, Xte, ytr, yva, yte = split(task, X, y, seed)
        if task == "mc":
            M, kw = lgb.LGBMClassifier, dict(objective="multiclass")
        elif task == "clf":
            M, kw = lgb.LGBMClassifier, {}
        else:
            M, kw = lgb.LGBMRegressor, {}
        for n_leaves, depth in STRUCT:
            m = M(num_leaves=n_leaves, max_depth=depth, n_estimators=n_est, max_bin=255,
                  verbose=-1, random_state=seed, n_jobs=1, **kw).fit(Xtr, ytr)
            roots, _ = tree_roots(m.booster_)
            for label, k in settings:
                lb = layout_bits(roots, Xtr.shape[1], depth, **k)
                rows.append(dict(dataset=ds, depth=depth, setting=label,
                                 gain=lb["reference"] / lb["succinct"],
                                 hybrid_gain=lb["reference"] / lb["hybrid"]))
    df = pd.DataFrame(rows)
    return (df.pivot_table(index="depth", columns="setting", values="gain"),
            df.pivot_table(index="depth", columns="setting", values="hybrid_gain"))
