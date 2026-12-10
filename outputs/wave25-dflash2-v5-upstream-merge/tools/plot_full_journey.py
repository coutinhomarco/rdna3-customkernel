#!/usr/bin/env python3
"""Generate the end-to-end RDNA3 optimization chart through Wave 25."""

import json
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
DATA_W16 = os.path.join(REPO, "outputs/wave16-kernel-fusion-dispatch-reduction/data")

with open(os.path.join(DATA_W16, "ab_results.json")) as f:
    ab = json.load(f)
with open(os.path.join(DATA_W16, "tap_v2_sweep.json")) as f:
    tap = json.load(f)

plt.rcParams.update(
    {
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#e6edf3",
        "text.color": "#e6edf3",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "grid.color": "#21262d",
        "font.family": "DejaVu Sans",
    }
)

fig = plt.figure(figsize=(19.5, 11.4), dpi=180)
gs = fig.add_gridspec(2, 2, height_ratios=[1.18, 1.0], hspace=0.40, wspace=0.18)

fig.suptitle(
    "AMD Radeon RX 7900 XT (RDNA3 / gfx1100): Complete Optimization Journey (Stock HIP -> Wave 25)",
    fontsize=16.5,
    fontweight="bold",
    color="#ffffff",
    y=0.968,
)

# ---------------------------------------------------------------------------
# Panel A (Top, full width): Qwen4-35B-A3B progression across Waves 0 -> 25
# ---------------------------------------------------------------------------
axA = fig.add_subplot(gs[0, :])

q4_points = [
    ("Stock HIP\n(0K)", 65.97, "stock"),
    ("W6\n(120K)", 41.29, "w6"),
    ("W6\n(63.3K)", 56.22, "w6"),
    ("W6\n(0K)", 106.50, "w6"),
    ("W13\n(0K)", 188.60, "w13"),
    ("W16\n(0K)", 214.00, "w16"),
    ("W17\n(0K)", 239.00, "w17"),
    ("W18\n(120K)", 218.13, "w18"),
    ("W18\n(63.3K)", 245.40, "w18"),
    ("W18\n(0K)", 257.43, "w18"),
    ("W19 v3\n(120K)", 234.82, "w19"),
    ("W19 v3\n(63.3K)", 247.98, "w19"),
    ("W20 v3\n(Agent 12)", 244.53, "w20"),
    ("W20 v3\n(120K)", 272.33, "w20"),
    ("W20 v4\n(63.3K)", 279.34, "w20"),
    ("W20 v4\n(0K Core)", 293.39, "w20"),
    ("W20 v4\n(0K Reason)", 344.70, "w20"),
    ("W24 GSQ\n(128K -np2)", 259.64, "w24"),
    ("W24 GSQ\n(64K)", 262.95, "w24"),
    ("W24 GSQ\n(120K)", 281.36, "w24"),
    ("W24 GSQ\n(256K+Vis)", 283.17, "w24"),
    ("W25 v5\n(REAL-12)", 243.79, "w25"),
    ("W25 v5\n(Agent 12)", 267.96, "w25"),
    ("W25 v5\n(63.3K)", 275.81, "w25"),
    ("W25 v5\n(120K)", 289.55, "w25"),
]

cat_colors = {
    "stock": "#6e7681",
    "w6": "#8b949e",
    "w13": "#388bfd",
    "w16": "#58a6ff",
    "w17": "#a371f7",
    "w18": "#d2a8ff",
    "w19": "#ffa657",
    "w20": "#f778ba",
    "w24": "#00e5a3",
    "w25": "#58d1ff",
}

x = np.arange(len(q4_points))
vals = [p[1] for p in q4_points]
colors = [cat_colors[p[2]] for p in q4_points]
labels = [p[0] for p in q4_points]

bars = axA.bar(x, vals, width=0.66, color=colors, edgecolor="#0d1117", linewidth=0.8, zorder=3)
axA.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
axA.set_ylim(0, 460)
axA.set_ylabel("Decode Throughput (tok/s)", fontsize=11, fontweight="bold")
axA.set_xticks(x)
axA.set_xticklabels(labels, fontsize=8.0, rotation=24, ha="right")

for i, (bar, val) in enumerate(zip(bars, vals)):
    axA.text(
        bar.get_x() + bar.get_width() / 2,
        val + 5.0,
        f"{val:.1f}",
        ha="center",
        va="bottom",
        fontsize=7.9,
        fontweight="bold" if i >= 12 else "normal",
        color="#ffffff" if i >= 12 else "#c9d1d9",
    )

for div in [0.5, 3.5, 6.5, 9.5, 11.5, 16.5, 20.5]:
    axA.axvline(div, color="#30363d", linestyle=":", linewidth=1.2, zorder=2)

era_spans = [
    (0, 0, "Stock", "#8b949e"),
    (1, 3, "W1-6\nKV + Q8", "#8b949e"),
    (4, 6, "W7-17\nHIP + Fusion + K-Pool", "#58a6ff"),
    (7, 9, "W18\n0->120K Flat", "#d2a8ff"),
    (10, 11, "W19\nPost-Train", "#ffa657"),
    (12, 16, "W20: Kernel Squeeze\n+ MTP v4 (344.7 t/s)", "#f778ba"),
    (17, 20, "W21-24: GSQ-RCO\n283 t/s @ 256K+Vis", "#00e5a3"),
    (21, 24, "W25: DFlash2 v5\n+ Upstream (-530 MiB)", "#58d1ff"),
]
for s, e, txt, col in era_spans:
    axA.text(
        (s + e) / 2,
        444,
        txt,
        ha="center",
        va="top",
        fontsize=8.4,
        fontweight="bold",
        color=col,
    )

axA.annotate(
    "4.45x vs Stock 0K\n(5.23x Reasoning)",
    xy=(16, 344.7),
    xytext=(12.6, 355),
    arrowprops=dict(arrowstyle="->", color="#f778ba", lw=1.4),
    fontsize=8.6,
    fontweight="bold",
    color="#f778ba",
    ha="center",
)

axA.annotate(
    "7.01x vs W6 120K\n(-530 MiB VRAM)",
    xy=(24, 289.55),
    xytext=(21.8, 358),
    arrowprops=dict(arrowstyle="->", color="#58d1ff", lw=1.4),
    fontsize=8.6,
    fontweight="bold",
    color="#58d1ff",
    ha="center",
)

axA.set_title(
    "Qwen4-35B-A3B (MoE 30 GDN + 10 QSA): Stock HIP (66.0 t/s) -> Wave 20 v4 (344.7 t/s Reason) -> Wave 24 (283.2 t/s @ 256K+Vis) -> Wave 25 v5 (289.6 t/s @ 120K)",
    fontsize=11.0,
    fontweight="bold",
    pad=10,
    color="#e6edf3",
)

# ---------------------------------------------------------------------------
# Panel B (Bottom-Left): Inkling-2-Mini / Qwen3.8-27B Dense
# ---------------------------------------------------------------------------
axB = fig.add_subplot(gs[1, 0])

q27_items = [
    ("W15\n3D_on", ab["W15_3D_on"]["tok_s"], "#8b949e"),
    ("W16\n4A", ab["W16_4A"]["tok_s"], "#58a6ff"),
    ("W16\n4B", ab["W16_4B"]["tok_s"], "#58a6ff"),
    ("W16\n4C", ab["W16_4C"]["tok_s"], "#58a6ff"),
    ("W16\n4D", ab["W16_4D"]["tok_s"], "#388bfd"),
    ("W16\n4E", ab["W16_4E"]["tok_s"], "#388bfd"),
    ("W16\n4F", ab["W16_4F"]["tok_s"], "#a371f7"),
    ("TAP v2\nCoding", tap["3_v2_attn_mix"]["coding"]["tok_s"], "#00e5a3"),
    ("TAP v2\nTool", tap["3_v2_attn_mix"]["tool_call"]["tok_s"], "#00e5a3"),
    ("TAP v2\nReason", tap["3_v2_attn_mix"]["reasoning"]["tok_s"], "#00e5a3"),
    ("TAP v2 K4\nReason", tap["k4_q6k_v2"]["reasoning"]["tok_s"], "#56d364"),
]

xb = np.arange(len(q27_items))
vb = [x[1] for x in q27_items]
cb = [x[2] for x in q27_items]
lb = [x[0] for x in q27_items]

barsB = axB.bar(xb, vb, width=0.64, color=cb, edgecolor="#0d1117", linewidth=0.8, zorder=3)
axB.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
axB.set_ylim(0, 295)
axB.set_ylabel("Decode Throughput (tok/s)", fontsize=10.5, fontweight="bold")
axB.set_xticks(xb)
axB.set_xticklabels(lb, fontsize=8.0)

for i, (bar, val) in enumerate(zip(barsB, vb)):
    axB.text(
        bar.get_x() + bar.get_width() / 2,
        val + 4.0,
        f"{val:.1f}",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold" if i >= 6 else "normal",
        color="#ffffff" if i >= 6 else "#c9d1d9",
    )

axB.axvline(6.5, color="#30363d", linestyle=":", linewidth=1.2)
axB.set_title(
    "Inkling-2-Mini (Qwen3.8-27B Dense): Fusion + TAP v2 (137.5 -> 255.5 t/s)",
    fontsize=11.0,
    fontweight="bold",
    pad=8,
)

# ---------------------------------------------------------------------------
# Panel C (Bottom-Right): Long-Context, Agent & Prefill Speedups
# ---------------------------------------------------------------------------
axC = fig.add_subplot(gs[1, 1])

lc_groups = [
    "64K\nDecode",
    "120K\nDecode",
    "Agent Replay\n(12 Sessions)",
    "REAL-12\n(Held-Out)",
    "Prefill 64K\n(x10 tok/s)",
]
lc_base = [56.22, 41.29, 204.88, 207.73, 79.95]
lc_mid = [245.40, 234.82, 244.53, 212.38, 303.90]
lc_best = [279.34, 289.55, 267.96, 243.79, 312.04]
mults = ["4.97x", "7.01x", "+30.8%", "+17.4%", "3.90x"]

xc = np.arange(len(lc_groups))
w = 0.25

b1 = axC.bar(xc - w, lc_base, width=w, color="#6e7681", label="Baseline (W6 / W18 / Base v2)", zorder=3)
b2 = axC.bar(xc, lc_mid, width=w, color="#a371f7", label="Mid (W18 / W19 / W20 / v4)", zorder=3)
b3 = axC.bar(xc + w, lc_best, width=w, color="#58d1ff", label="Wave 24-25 Best", zorder=3)

axC.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
axC.set_ylim(0, 425)
axC.set_ylabel("Throughput (tok/s, Prefill / 10)", fontsize=10.5, fontweight="bold")
axC.set_xticks(xc)
axC.set_xticklabels(lc_groups, fontsize=8.6)
axC.legend(loc="upper left", fontsize=8.4, framealpha=0.85, facecolor="#161b22", edgecolor="#30363d")

for bars_grp, col in [(b1, "#c9d1d9"), (b2, "#d2a8ff"), (b3, "#ffffff")]:
    for bar in bars_grp:
        h = bar.get_height()
        axC.text(
            bar.get_x() + bar.get_width() / 2,
            h + 4.0,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.7,
            fontweight="bold" if col == "#ffffff" else "normal",
            color=col,
        )

for i, (bar, mult) in enumerate(zip(b3, mults)):
    axC.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 20.0,
        mult,
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color="#58d1ff",
    )

axC.set_title(
    "Long-Context, Real Agent / REAL-12 Replay & Prefill Gains (through Wave 25)",
    fontsize=11.0,
    fontweight="bold",
    pad=8,
)

fig.text(
    0.5,
    0.012,
    "Hardware: Single AMD Radeon RX 7900 XT (20 GB GDDR6, gfx1100, ROCm/HIP 7.x, Linux) | "
    "Wave 25 (1c6df2aff): DFlash2 v5 + upstream merge (-530 MiB VRAM, 70 MiB GTT, 0 spill)",
    ha="center",
    fontsize=9.2,
    color="#8b949e",
)

out_docs = os.path.join(REPO, "docs/full_journey_from_stock_hip.png")
fig.savefig(out_docs, dpi=180, bbox_inches="tight", facecolor="#0d1117")
print(f"Saved {out_docs}")
