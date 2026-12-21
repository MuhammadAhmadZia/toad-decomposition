"""Figures for the journal version, drawn at the final printed width (5.15 in, one Springer Nature column, by default).

Every figure is drawn from the scored grid alone. Call ``apply_style`` (or the
caller's own style) before drawing.
"""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from .analysis import BUDGETS, envelope

PRETTY = {"breast_cancer": "Breast Cancer", "california_housing": "California Housing",
          "covertype_binary": "Covertype (binary)", "covertype_multiclass": "Covertype (7 classes)",
          "kin8nm": "kin8nm", "kr-vs-kp": "KR-vs-KP", "mushroom": "Mushroom",
          "wine_quality": "Wine Quality"}
ORDER = ["breast_cancer", "kr-vs-kp", "mushroom", "covertype_binary",
         "covertype_multiclass", "wine_quality", "california_housing", "kin8nm"]
METRIC = {"reg": "R²", "clf": "accuracy", "mc": "accuracy"}  # used as "test <metric>"

# colour bound to each storage/coding arm, reused in every figure
C = {"fp32": "#9A9A9A", "fp16": "#6B6B6B", "reference": "#2C5F8D", "succinct": "#4F86B5",
     "hybrid": "#3F7A5E", "leaf": "#B5533C", "thr": "#5B6FB5", "quant": "#C08A1E",
     "catboost": "#7B5EA7", "none": "#4A4A4A"}


def _needs_ylabel(axes, ax, ds, grid):
    """Label the first panel of a row, and any panel whose metric differs from its left neighbour."""
    flat = list(axes.flat)
    i = flat.index(ax)
    if i % axes.shape[1] == 0:
        return True
    task = lambda name: grid.loc[grid.dataset == name, "task"].iloc[0]
    return METRIC[task(ds)] != METRIC[task(ORDER[i - 1])]


def _kb(x, _):
    return f"{x:g}"


def coding_figure(grid, path, width=5.15):
    """Test quality against stored size (hybrid layout) for each value-coding arm."""
    arms = [("no value coding", grid.arm.eq("lgb") & grid.max_bin.eq(255), "none", "o"),
            ("leaf clustering", grid.arm.eq("lgb+leaf"), "leaf", "^"),
            ("threshold clustering", grid.arm.eq("lgb+thr"), "thr", "s"),
            ("8-bit leaves", grid.arm.eq("lgb+quant") & grid.k.eq(8), "quant", "D")]
    fig, axes = plt.subplots(2, 4, figsize=(width, 3.9))
    for ax, ds in zip(axes.flat, ORDER):
        d = grid[grid.dataset == ds]
        task = d.task.iloc[0]
        for label, mask, key, mk in arms:
            s = d[mask.loc[d.index]].groupby("config")[["hybrid_kb", "metric"]].mean()
            ax.scatter(s.hybrid_kb, s.metric, s=6, marker=mk, color=C[key], alpha=0.75,
                       linewidths=0, label=label)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(_kb))
        ax.set_title(PRETTY[ds], loc="left", fontsize=7)
        if _needs_ylabel(axes, ax, ds, grid):
            ax.set_ylabel(f"test {METRIC[task]}")
        lo = d[d.arm == "lgb"].metric.quantile(0.05)
        hi = d.metric.max()
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        ax.margins(x=0.04)
    fig.supxlabel("stored size under the hybrid layout (KB)")
    handles = [Line2D([], [], marker=mk, ls="", color=C[key], label=label, markersize=4)
               for label, _, key, mk in arms]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.3, h_pad=0.8)
    fig.savefig(path)
    return fig


def depth_figure(dt, path, width=5.15):
    """Size reduction over the reference layout by configured depth, and how
    often each alternative is larger than the reference."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(width, 2.5))
    x = dt.index.values
    a.axhline(1.0, color="#6B6B6B", lw=0.8, ls=":")
    a.plot(x, dt.succinct_reduction, "-^", color=C["succinct"], ms=4, label="succinct layout")
    a.plot(x, dt.hybrid_reduction, "-o", color=C["hybrid"], ms=4, label="hybrid layout")
    a.set_xlabel("configured maximum depth")
    a.set_ylabel("reference size / layout size")
    a.set_title("Gain over the reference layout", loc="left")
    a.margins(0.04)
    b.axhline(0.0, color="#6B6B6B", lw=0.8, ls=":")
    b.plot(x, dt.succinct_worst_overhead_pct, "-^", color=C["succinct"], ms=4,
           label="succinct layout")
    b.plot(x, dt.hybrid_worst_overhead_pct, "-o", color=C["hybrid"], ms=4,
           label="hybrid layout")
    b.set_xlabel("configured maximum depth")
    b.set_ylabel("worst-case size above reference (%)")
    b.set_title("Worst case against the reference", loc="left")
    b.margins(0.06)
    for ax in (a, b):
        ax.set_xticks(x)
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.5)
    fig.savefig(path)
    return fig


def envelope_figure(grid, path, width=5.15):
    """Best test quality reachable within each memory budget (choice by validation)."""
    curves = [("float32 dense", "lgb", None, "fp32_kb", "fp32", ":", "o"),
              ("reference", "lgb", None, "reference_kb", "reference", "-", "s"),
              ("hybrid", "lgb", None, "hybrid_kb", "hybrid", "-", "o"),
              ("hybrid + leaf clust.", "lgb+leaf", None, "hybrid_kb", "leaf", "-", "^"),
              ("CatBoost oblivious", "catboost_oblivious", None, "reference_kb", "catboost", "--", "*")]
    fig, axes = plt.subplots(2, 4, figsize=(width, 3.9))
    for ax, ds in zip(axes.flat, ORDER):
        d = grid[grid.dataset == ds]
        task = d.task.iloc[0]
        allv = []
        for label, arm, _, col, key, ls, mk in curves:
            sub = d[d.arm == arm]
            if arm == "lgb":
                sub = sub[sub.max_bin == 255]
            y = envelope(sub, col)
            ax.plot(BUDGETS, y, ls=ls, marker=mk, ms=3, lw=1.0, color=C[key], label=label)
            allv.extend(y[np.isfinite(y)])
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(_kb))
        ax.set_title(PRETTY[ds], loc="left", fontsize=7)
        if _needs_ylabel(axes, ax, ds, grid):
            ax.set_ylabel(f"test {METRIC[task]}")
        if allv:
            lo, hi = np.percentile(allv, 10), max(allv)
            ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.06 * (hi - lo))
        ax.margins(x=0.04)
    fig.supxlabel("memory budget (KB)")
    handles = [Line2D([], [], ls=ls, marker=mk, ms=3, color=C[key], label=label)
               for label, _, _, _, key, ls, mk in curves]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.02), handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.3, h_pad=0.8)
    fig.savefig(path)
    return fig
