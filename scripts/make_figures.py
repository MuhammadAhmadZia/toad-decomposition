#!/usr/bin/env python3
"""Draw Figures 2 to 4 from the results folder.

    python scripts/make_figures.py --results results --out figures
"""
from __future__ import annotations
import argparse, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from toaddecomp import figures as F


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 600, "savefig.bbox": "tight"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=float, default=5.15,
                    help="final printed width in inches (Springer Nature single column: 5.15)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    g = pd.read_csv(os.path.join(a.results, "all_results.csv"))
    dt = pd.read_csv(os.path.join(a.results, "table_depth.csv"), index_col=0)
    for ext in ("pdf", "png"):
        F.depth_figure(dt, os.path.join(a.out, f"fig2_depth.{ext}"), width=a.width)
        F.coding_figure(g, os.path.join(a.out, f"fig3_value_coding.{ext}"), width=a.width)
        F.envelope_figure(g, os.path.join(a.out, f"fig4_envelopes.{ext}"), width=a.width)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
