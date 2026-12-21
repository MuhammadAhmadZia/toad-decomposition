"""Methodology diagram (Figure 1) for the journal version.

    python scripts/make_methodology_figure.py fig1_methodology.pdf [width_in]

Pure matplotlib. Colour encodes when a factor acts: two factors change the
fitted model, one edits it afterwards, one only changes how an unchanged model
is counted.
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

W_IN = float(sys.argv[2]) if len(sys.argv) > 2 else 5.15
H_IN = W_IN * 0.74
FS_HEAD, FS_BODY, FS_SMALL = 8, 7, 7
C_TRAIN, C_POST, C_ACCOUNT = "#2C5F8D", "#B5533C", "#3F7A5E"
C_NEUTRAL, C_LIGHT, C_EDGE = "#454545", "#F4F4F4", "#6B6B6B"

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(W_IN, H_IN))
ax = fig.add_axes([0.0, 0.0, 1.0, 0.92])   # use the full width: boxes are sized in data units
ax.set_xlim(-0.6, 100.6); ax.set_ylim(0, 70); ax.axis("off")


def box(x, y, w, h, title, lines, edge, fill="white", fs_t=FS_BODY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                linewidth=1.1, edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=fs_t,
            color=edge, fontweight="bold")
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 6.4 - i * 3.3, ln, ha="center", va="center",
                fontsize=FS_SMALL, color="#333333")


def arrow(x1, y1, x2, y2, c=C_NEUTRAL):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
                                 linewidth=1.0, color=c, shrinkA=0, shrinkB=0))


# input
box(10, 60, 80, 8, "Tabular benchmarks",
    ["8 datasets  ·  12 seeds  ·  train / validation / test split"], C_EDGE, C_LIGHT, FS_HEAD)

# four factors
F = [("F1 Learner", ["LightGBM (leaf-wise)", "CatBoost (oblivious)"], C_TRAIN),
     ("F2 Model size", ["leaves, depth", "trees, bins"], C_TRAIN),
     ("F3 Layout", ["float32 / float16", "reference array", "succinct (LOUDS)",
                            "hybrid (per tree)"], C_ACCOUNT),
     ("F4 Value coding", ["threshold clustering", "leaf clustering", "leaf quantisation"], C_POST)]
XS, FW, YF, HF = [0, 25.33, 50.67, 76], 24, 35.5, 19
for x, (t, lines, c) in zip(XS, F):
    arrow(x + FW / 2, 60, x + FW / 2, YF + HF + 0.4)
    box(x, YF, FW, HF, t, lines, c)
ax.text(XS[0] + FW + 1, YF - 2.6, "change the fitted model", ha="center", va="center",
        fontsize=FS_SMALL, color=C_TRAIN, style="italic")
ax.plot([XS[0] + 2, XS[0] + 2, XS[1] + FW - 2, XS[1] + FW - 2],
        [YF - 0.6, YF - 1.2, YF - 1.2, YF - 0.6], color=C_TRAIN, lw=0.8)
ax.text(XS[2] + FW / 2, YF - 2.6, "model unchanged", ha="center", va="center",
        fontsize=FS_SMALL, color=C_ACCOUNT, style="italic")
ax.text(XS[3] + FW / 2, YF - 2.6, "post-hoc edit", ha="center", va="center",
        fontsize=FS_SMALL, color=C_POST, style="italic")

# merge bus
YB = 30
for x, (_, _, c) in zip(XS, F):
    ax.plot([x + FW / 2, x + FW / 2], [YF - 4.4, YB], color=c, lw=1.0)
ax.plot([XS[0] + FW / 2, XS[3] + FW / 2], [YB, YB], color=C_NEUTRAL, lw=1.0)

# two measurements
YM, HM = 15, 11.5
arrow(25, YB, 25, YM + HM + 0.4)
arrow(75, YB, 75, YM + HM + 0.4)
box(3, YM, 44, HM, "Memory accounting",
    ["published layout, from its source code;", "every model priced under every layout"],
    C_NEUTRAL)
box(53, YM, 44, HM, "Predictive quality",
    ["models chosen on validation data,", "quality reported on test data"], C_NEUTRAL)

# result
arrow(25, YM, 40, 11.9)
arrow(75, YM, 60, 11.9)
box(18, 0.5, 64, 11, "Matched-quality compression ratio",
    ["smallest model reaching a quality level, against",
     "the same learner's float32 baseline; 95% CI over seeds"], C_NEUTRAL, C_LIGHT)

handles = [Line2D([], [], color=C_TRAIN, lw=2.4, label="acts during training"),
           Line2D([], [], color=C_POST, lw=2.4, label="edits a fitted model"),
           Line2D([], [], color=C_ACCOUNT, lw=2.4, label="representation only")]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=FS_SMALL,
          frameon=False, ncol=3, handlelength=1.6, columnspacing=2.0)

out = sys.argv[1] if len(sys.argv) > 1 else "methodology.png"
fig.savefig(out, dpi=600, bbox_inches="tight", facecolor="white")
print("wrote", out)
