#!/usr/bin/env python3
"""Generate the complete RX 7900 XT (gfx1100) optimization journey graph from literal Stock ROCm/HIP through Wave 19."""
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
W16 = os.path.join(REPO, "outputs/wave16-kernel-fusion-dispatch-reduction")
ab = json.load(open(os.path.join(W16, "data/ab_results.json")))
sw = json.load(open(os.path.join(W16, "data/tap_v2_sweep.json")))

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "xtick.color": "#c9d1d9",
    "ytick.color": "#c9d1d9",
    "text.color": "#e6edf3",
    "grid.color": "#21262d",
    "grid.linestyle": "--",
    "grid.alpha": 0.72,
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
})

fig = plt.figure(figsize=(21, 13), dpi=180)
gs = gridspec.GridSpec(
    2, 2, height_ratios=[1.22, 1.0], hspace=0.34, wspace=0.18,
    left=0.05, right=0.97, top=0.915, bottom=0.065,
)

fig.suptitle(
    "AMD RX 7900 XT (gfx1100) — Complete Journey from Literal Stock ROCm/HIP Through All 19 Waves (Up to 5.69× at 120K Context)",
    fontsize=14.8, fontweight="bold", y=0.968, color="#f0f6fc",
)

# =====================================================================
# PANEL A (TOP FULL WIDTH): Qwen4-35B-A3B — Literal Stock HIP -> Wave 19
# =====================================================================
axA = fig.add_subplot(gs[0, :])

q4_points = [
    # (label, value, category, plain_b1_val_or_None)
    ("Stock HIP\nW0 (Plain)",       65.97,  "stock",    65.97),
    ("Stock HIP\nW0 (+MTP)",        92.60,  "stock",    None),
    ("W1\nActCache",                97.90,  "w1_6",     69.98),
    ("W2\nQ8_smallK",               98.10,  "w1_6",     74.51),
    ("W3\nHC_POST*",                89.90,  "w1_6",     77.06),
    ("W4\nHC_PRE",                 101.60,  "w1_6",     76.89),
    ("W5b\nRMS+Q8",                 94.30,  "w1_6",     76.67),
    ("W6\nQ3XL/IQ3S",              110.20,  "w1_6",     85.00),
    ("W11\nShared+MTP2",           118.19,  "w11_14",   86.56),
    ("W12D\nPLE+DF2",              116.78,  "w11_14",   86.74),
    ("W13\nRoofline",              128.74,  "w11_14",   90.46),
    ("W14\nBatched+IQ3",           133.72,  "w11_14",   None),
    ("W15 P0\nCoding Base",        119.40,  "w15",      None),
    ("W15 P1\nStaged+Argmax",      129.48,  "w15",      None),
    ("W15 P2\nLRU Graph",          130.15,  "w15",      None),
    ("W15 3A\nHC Scale",           131.60,  "w15",      None),
    ("W15 3B\nGDN+Concat",         140.70,  "w15",      None),
    ("W15 3C\nQSA FWHT",           142.05,  "w15",      None),
    ("W15 3D\nTopK+SwiGLU",        143.61,  "w15",      None),
    ("W15 (Stock\nClk Base)",      ab["W15_3D_on"]["tok_s"], "w16_base", None),
    ("W16 4A\nDraft Q8",           ab["W16_4A"]["tok_s"],    "w16", None),
    ("W16 4B\nGDN MMQ",            ab["W16_4B"]["tok_s"],    "w16", None),
    ("W16 4C\nMoE+ShExp",          ab["W16_4C"]["tok_s"],    "w16", None),
    ("W16 4D\nHC Pre-MLP",         ab["W16_4D"]["tok_s"],    "w16", None),
    ("W16 4E\nQSA+TopK",           ab["W16_4E"]["tok_s"],    "w16", None),
    ("W16 4F\n0 Rebuilds",         ab["W16_4F"]["tok_s"],    "w16", 114.00),
    ("v2+Tap\nK=3 Coding",         sw["3_v2_attn_mix"]["coding"]["tok_s"], "tap", None),
    ("v2+Tap\n3-Wkl Mean",         244.15,                   "tap", None),
    ("v2+Tap\nK=3 Reason",         290.01,                   "tap", None),
    ("W17\nK=3 Coding",            203.57,                   "w17", None),
    ("W17\n3-Wkl Mean",            254.45,                   "w17", None),
    ("W17\nK=3 Reason",            294.85,                   "w17", None),
    ("W18\n63K Mean",              245.40,                   "w18", None),
    ("W18\n0K Mean",               257.43,                   "w18", None),
    ("W18\n0K Reason",             300.02,                   "w18", None),
    ("W19 v3\n0K Coding",          216.50,                   "w19", None),
    ("W19 v3\nAgent (12)",         221.20,                   "w19", None),
    ("W19 v3\n120K Mean",          234.80,                   "w19", None),
    ("W19 v3\n63K Mean",           248.00,                   "w19", None),
]

cat_colors = {
    "stock":    "#6e7681",
    "w1_6":     "#388bfd",
    "w11_14":   "#8957e5",
    "w15":      "#1f6feb",
    "w16_base": "#58a6ff",
    "w16":      "#2ea043",
    "tap":      "#f78166",
    "w17":      "#d29922",
    "w18":      "#ffa657",
    "w19":      "#39d353",
}

xA = np.arange(len(q4_points))
yA = [p[1] for p in q4_points]
cA = [cat_colors[p[2]] for p in q4_points]
lblA = [p[0] for p in q4_points]

barsA = axA.bar(xA, yA, color=cA, width=0.72, edgecolor="#30363d", linewidth=0.7, zorder=2)

# Overlay Plain B=1 progression line
bx = [i for i, p in enumerate(q4_points) if p[3] is not None]
by = [p[3] for p in q4_points if p[3] is not None]
axA.plot(
    bx, by, color="#7ee787", marker="o", linewidth=2.2, markersize=5.5, linestyle="-", zorder=4,
    label="Plain B=1 Decode (No Spec): 65.97 → 114.00 t/s (+72.8% vs Stock HIP)",
)
for xi, yi in zip(bx, by):
    if xi in (0, 7, 10, 25):
        dy = -14 if xi != 0 else 8
        va = "top" if dy < 0 else "bottom"
        if xi != 0:
            axA.text(
                xi, yi + dy, f"B=1: {yi:.1f}", ha="center", va=va, fontsize=7.4,
                color="#7ee787", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="#0d1117", ec="#2ea043", alpha=0.88),
            )

for i, (b, v) in enumerate(zip(barsA, yA)):
    axA.text(
        b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.1f}", ha="center", va="bottom",
        fontsize=6.7, fontweight="bold", rotation=90 if i < 32 else 0,
        color="#f0f6fc" if i >= 32 else "#c9d1d9",
    )

for vx in [1.5, 7.5, 11.5, 18.5, 25.5, 28.5, 31.5, 34.5]:
    axA.axvline(vx, color="#8b949e", linestyle=":", linewidth=1.0)

era_y = 315
axA.text(0.5,  era_y, "Stock HIP",          ha="center", fontsize=7.9, color="#8b949e", fontweight="bold")
axA.text(4.5,  era_y, "Qwen4 W1–W6",        ha="center", fontsize=7.9, color="#58a6ff", fontweight="bold")
axA.text(9.5,  era_y, "W11–W14 (DFlash2)",  ha="center", fontsize=7.9, color="#bc8cff", fontweight="bold")
axA.text(15.0, era_y, "Wave 15 (P0→3D)",    ha="center", fontsize=7.9, color="#79c0ff", fontweight="bold")
axA.text(22.0, era_y, "Wave 16 (4A→4F)",    ha="center", fontsize=7.9, color="#56d364", fontweight="bold")
axA.text(27.0, era_y, "Tap+v2",             ha="center", fontsize=7.9, color="#f78166", fontweight="bold")
axA.text(30.0, era_y, "W17",                ha="center", fontsize=7.9, color="#d29922", fontweight="bold")
axA.text(33.0, era_y, "Wave 18",            ha="center", fontsize=7.9, color="#ffa657", fontweight="bold")
axA.text(36.5, era_y, "Wave 19 (v3)",       ha="center", fontsize=7.9, color="#39d353", fontweight="bold")

axA.annotate(
    "4.55× Stock HIP\n(W18 0K Reason: 300.0 t/s)", xy=(34, 300.0), xytext=(21.5, 268),
    arrowprops=dict(arrowstyle="->", color="#ffa657", lw=1.5, connectionstyle="arc3,rad=-0.08"),
    fontsize=8.2, fontweight="bold", color="#ffa657", ha="center",
    bbox=dict(boxstyle="round,pad=0.30", fc="#0d1117", ec="#ffa657", lw=1.0),
)

axA.set_xticks(xA)
axA.set_xticklabels(lblA, fontsize=6.4, rotation=34, ha="right")
axA.set_ylim(0, 340)
axA.set_xlim(-0.7, len(q4_points) - 0.3)
axA.set_ylabel("Decode Throughput (tok/s)")
axA.set_title(
    "A. Qwen4-35B-A3B Full Progression — Literal Stock ROCm/HIP (59b7165) → Wave 18 (300.0 t/s Peak) → Wave 19 (DFlash2-Q6_K-v3 Post-Training)",
    fontweight="bold", pad=10,
)
axA.grid(axis="y")
axA.legend(loc="upper left", bbox_to_anchor=(0.005, 0.88), fontsize=8.5, facecolor="#0d1117", edgecolor="#30363d")

# =====================================================================
# PANEL B (BOTTOM-LEFT): Qwen3.8-27B — Stock HIP -> Phase 0 -> Waves 6..10
# =====================================================================
axB = fig.add_subplot(gs[1, 0])

q38_labels = [
    "Stock\nHIP", "Stock\nVulkan", "Phase 0\nv1", "Phase 0\nv2", "Phase 0\nv3",
    "Phase 0\nv3.1", "Context\nTuned", "Wave 6\nMatVec", "Wave 7\nAttn", "Wave 8A\nSwiGLU",
    "Wave 8B\nStrict", "Wave 10\nVSkip+Trim",
]
xB = np.arange(len(q38_labels))

q38_128_cod  = [33.80, 44.40, 53.24, 69.45, 71.78, 72.71, 77.02, np.nan, np.nan, np.nan, 77.20, 103.70]
q38_128_copy = [50.22, 57.60, 59.55, 78.09, 80.62, 81.51, 89.76, 98.25, 106.83, 108.41, 109.37, np.nan]
q38_64_cod   = [57.28, 59.89, 65.50, 76.37, 79.46, 80.57, 87.17, np.nan, np.nan, np.nan, 82.03, 119.85]


def plot_sparse(ax, xs, ys, **kw):
    valid = [(x, y) for x, y in zip(xs, ys) if not np.isnan(y)]
    ax.plot([p[0] for p in valid], [p[1] for p in valid], **kw)
    return valid


v64  = plot_sparse(axB, xB, q38_64_cod,   marker="s", linewidth=2.3, markersize=6, color="#3fb950", label="64K Coding (Stock HIP 57.3 → W10 119.9 t/s, 2.09×)")
v128 = plot_sparse(axB, xB, q38_128_copy, marker="^", linewidth=2.3, markersize=6, color="#ffa657", label="128K Exact Copy (Stock HIP 50.2 → W8B 109.4 t/s, 2.18×)")
vc12 = plot_sparse(axB, xB, q38_128_cod,  marker="o", linewidth=2.3, markersize=6, color="#58a6ff", label="128K Coding (Stock HIP 33.8 → W10 103.7 t/s, 3.07×)")

for xi, yi in v64:
    if xi in (0, 2, 3, 6, 10, 11):
        dy = 4.0 if xi not in (6, 10) else (-8.5 if xi == 6 else -9.0)
        axB.text(xi, yi + dy, f"{yi:.1f}", ha="center", va="bottom", fontsize=7.5, color="#56d364", fontweight="bold")
for xi, yi in v128:
    if xi in (0, 6, 7, 8, 9, 10):
        dy = 4.8 if xi == 6 else (3.5 if xi != 0 else -8.5)
        axB.text(xi, yi + dy, f"{yi:.1f}", ha="center", va="bottom", fontsize=7.5, color="#ffa657", fontweight="bold")
for xi, yi in vc12:
    if xi in (0, 1, 3, 6, 10, 11):
        dy = -9.5 if xi not in (11,) else -11.0
        axB.text(xi, yi + dy, f"{yi:.1f}", ha="center", va="bottom", fontsize=7.5, color="#79c0ff", fontweight="bold")

axB.set_xticks(xB)
axB.set_xticklabels(q38_labels, fontsize=7.6)
axB.set_ylim(20, 136)
axB.set_ylabel("Decode Throughput (tok/s)")
axB.set_title("B. Qwen3.8-27B — Literal Stock ROCm/HIP (e6d624b9a) → Phase 0 → Waves 6–10 (64K & 128K)", fontweight="bold", pad=10)
axB.grid(True)
axB.legend(loc="upper left", fontsize=7.9, facecolor="#0d1117", edgecolor="#30363d")

# =====================================================================
# PANEL C (BOTTOM-RIGHT): Long-Context (64K/128K), Agent & Prefill (Wave 19!)
# =====================================================================
axC = fig.add_subplot(gs[1, 1])

lc_groups = [
    "Qwen4 64K\nDecode (63.3K)",
    "Qwen4 128K\nDecode (120K)",
    "Qwen4 Agent\nReplay (12)",
    "Qwen4 Prefill\n128K (÷20 t/s)",
    "Inkling-2-Mini\n64K Copy",
]
lc_base_lbl = ["W6\n56.2",   "W6\n41.3",   "W18 v2\n204.9", "W6\n799",    "Stock\n133.9"]
lc_mid_lbl  = ["W18\n245.4", "W18\n218.1", "W19 r1\n217.5", "W17\n2,864", "W9\n157.6"]
lc_best_lbl = ["W19\n248.0", "W19\n234.8", "W19 v3\n221.2", "W18\n2,891", "W9+ngm\n185.4"]

lc_base = [56.22,  41.29,  204.90, 799.45 / 20.0, 133.91]
lc_mid  = [245.40, 218.13, 217.50, 2864.2 / 20.0, 157.63]
lc_best = [248.00, 234.80, 221.20, 2890.6 / 20.0, 185.35]

xC = np.arange(len(lc_groups))
wC = 0.25
b1 = axC.bar(xC - wC, lc_base, width=wC, color="#6e7681", edgecolor="#30363d", label="Stock / Early Baseline (or W18 v2)")
b2 = axC.bar(xC,      lc_mid,  width=wC, color="#388bfd", edgecolor="#30363d", label="Prior Best (Wave 18 / W17 / W9)")
b3 = axC.bar(xC + wC, lc_best, width=wC, color="#2ea043", edgecolor="#30363d", label="Latest Validated (Wave 19 v3 / W18 / W9+ngram)")

for bars, lbls, col in [(b1, lc_base_lbl, "#8b949e"), (b2, lc_mid_lbl, "#79c0ff"), (b3, lc_best_lbl, "#56d364")]:
    for b, s in zip(bars, lbls):
        axC.text(
            b.get_x() + b.get_width() / 2, b.get_height() + 3.0, s, ha="center", va="bottom",
            fontsize=6.3, color=col, fontweight="bold",
        )

mults = ["4.41×", "5.69×", "+7.9%", "3.62×", "1.38×"]
for i, m in enumerate(mults):
    top_y = max(lc_base[i], lc_mid[i], lc_best[i]) + 28
    axC.text(
        i, top_y, m, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#ffa657",
        bbox=dict(boxstyle="round,pad=0.2", fc="#0d1117", ec="#f0883e", lw=0.9),
    )

axC.set_xticks(xC)
axC.set_xticklabels(lc_groups, fontsize=8.0)
axC.set_ylim(0, 315)
axC.set_ylabel("Decode tok/s  (or Prefill tok/s ÷ 20)")
axC.set_title("C. Long-Context (64K/128K), Held-Out Agent Replay & Prefill — Wave 19 (5.69× @ 120K, +7.9% Agent vs W18)", fontweight="bold", pad=10)
axC.grid(axis="y")
axC.legend(loc="upper center", ncol=3, fontsize=7.0, facecolor="#0d1117", edgecolor="#30363d")

fig.text(
    0.5, 0.010,
    "All data points drawn verbatim from repo benchmarks (docs/EARLY_EXPERIMENTS.md, docs/OPTIMIZATION_HISTORY.md, wave11–19 READMEs & JSONs).\n"
    "Wave 18 eliminates the QSA long-context knee (300.0 t/s peak reasoning); Wave 19 (DFlash2-Q6_K-v3 + zero-copy ngram-mod) reaches 248.0 t/s @ 63.3K, 234.8 t/s @ 120K (peak 242.0, 251.1 tool+ngram), and 221.2 t/s held-out agent replay.",
    ha="center", fontsize=7.8, color="#8b949e",
)

out_docs = os.path.join(REPO, "docs/full_journey_from_stock_hip.png")
fig.savefig(out_docs, dpi=180)
print("Saved:", out_docs)
