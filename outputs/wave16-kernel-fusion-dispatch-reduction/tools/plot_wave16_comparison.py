#!/usr/bin/env python3
"""Generate 4-panel Wave 16 + DFlash2 Tap/GGUF v2 progression & long-context scaling chart."""
import json, os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = "/home/marco/Projects/rdna3-customkernel"
REPO_W16 = os.path.join(REPO, "outputs/wave16-kernel-fusion-dispatch-reduction")
REPO_W15 = os.path.join(REPO, "outputs/wave15-spec-latency-reduction")

ab      = json.load(open(os.path.join(REPO_W16, "data/ab_results.json")))
sw      = json.load(open(os.path.join(REPO_W16, "data/tap_v2_sweep.json")))
w16_s   = json.load(open(os.path.join(REPO_W16, "data/w16_tap_short_k3.json")))
w16_60  = json.load(open(os.path.join(REPO_W16, "data/w16_tap_60k_k3.json")))
w16_60k4= json.load(open(os.path.join(REPO_W16, "data/w16_tap_60k_k4.json")))
w16_120 = json.load(open(os.path.join(REPO_W16, "data/w16_tap_120k_k3.json")))
w15_s   = json.load(open(os.path.join(REPO_W15, "data/final_release_short.json")))
w15_60  = json.load(open(os.path.join(REPO_W15, "data/final_release_60k.json")))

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
    "grid.alpha": 0.75,
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
})

fig, axes = plt.subplots(2, 2, figsize=(17.5, 10.8), dpi=180)
fig.suptitle(
    "AMD RX 7900 XT (gfx1100) — Wave 16 Kernel Fusion, DFlash2 Tap/v2 Fix & 0–120K Long-Context Scaling",
    fontsize=14.2, fontweight="bold", y=0.975, color="#f0f6fc"
)

# =====================================================================
# PANEL A: End-to-End Coding Throughput Progression (tok/s)
# =====================================================================
ax1 = axes[0, 0]
p1_labels = [
    "W14\nBase*", "W15\n3D_on*", "W15\n(post-rb)", "W16\n4A", "W16\n4B", "W16\n4C",
    "W16\n4D", "W16\n4E", "W16\n4F", "v2 GGUF\n(hc_mean)", "v2+Tap\nK=3 Q6K", "v2+Tap\nK=4 Q8"
]
p1_vals = [
    119.40, 143.61,
    ab["W15_3D_on"]["tok_s"], ab["W16_4A"]["tok_s"], ab["W16_4B"]["tok_s"],
    ab["W16_4C"]["tok_s"], ab["W16_4D"]["tok_s"], ab["W16_4E"]["tok_s"], ab["W16_4F"]["tok_s"],
    sw["2_v2_hc_mean"]["coding"]["tok_s"],
    w16_s["runs"]["coding"]["pred_tps"],
    sw["k4_Q8_0_v2"]["coding"]["tok_s"],
]
p1_colors = [
    "#6e7681", "#388bfd",
    "#58a6ff", "#3fb950", "#3fb950", "#3fb950", "#2ea043", "#2ea043", "#238636",
    "#d29922", "#f78166", "#ff7b72"
]
x1 = np.arange(len(p1_labels))
bars1 = ax1.bar(x1, p1_vals, color=p1_colors, width=0.68, edgecolor="#30363d", linewidth=0.8)
ax1.axvline(1.5, color="#8b949e", linestyle=":", linewidth=1.2)
ax1.text(1.6, 214, "Post-reboot\n(2880 MHz SCLK) →", fontsize=7.6, color="#8b949e", va="top")
for b, v in zip(bars1, p1_vals):
    ax1.text(b.get_x() + b.get_width()/2, v + 2.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
ax1.set_xticks(x1)
ax1.set_xticklabels(p1_labels, fontsize=7.6)
ax1.set_ylim(0, 226)
ax1.set_ylabel("Coding Throughput (tok/s)")
ax1.set_title("A. Coding Decode Progression (W14 → W16 4A–4F → Tap+v2)", fontweight="bold", pad=10)
ax1.grid(axis="y")

# =====================================================================
# PANEL B: Step Latency (ms) vs. GPU Dispatches / Cycle (roctracer)
# =====================================================================
ax2 = axes[0, 1]
p2_labels = ["W14*", "W15*", "W15\n(post-rb)", "4A", "4B", "4C", "4D", "4E", "4F", "4F+Tap"]
p2_ms = [
    16.811, 14.013,
    ab["W15_3D_on"]["parsed"]["metrics_med_p95"]["step_total_ms"]["med"],
    ab["W16_4A"]["parsed"]["metrics_med_p95"]["step_total_ms"]["med"],
    ab["W16_4B"]["parsed"]["metrics_med_p95"]["step_total_ms"]["med"],
    ab["W16_4C"]["parsed"]["metrics_med_p95"]["step_total_ms"]["med"],
    ab["W16_4D"]["parsed"]["metrics_med_p95"]["step_total_ms"]["med"],
    ab["W16_4E"]["parsed"]["metrics_med_p95"]["step_total_ms"]["med"],
    ab["W16_4F"]["parsed"]["metrics_med_p95"]["step_total_ms"]["med"],
    12.272,
]
p2_ops = [2459, 2056, 2056, 2002, 1762, 1562, 1329, 1209, 1209, 1184]
x2 = np.arange(len(p2_labels))
bars2 = ax2.bar(x2, p2_ms, width=0.58, color="#1f6feb", alpha=0.78, edgecolor="#388bfd", label="Median Step Latency (ms)")
for b, v in zip(bars2, p2_ms):
    ax2.text(b.get_x() + b.get_width()/2, 0.7, f"{v:.2f}ms", ha="center", va="bottom", fontsize=7.2, color="#ffffff", fontweight="bold", rotation=90)
ax2.set_xticks(x2)
ax2.set_xticklabels(p2_labels, fontsize=8.0)
ax2.set_ylim(0, 20.5)
ax2.set_ylabel("Unprofiled Step Latency (ms)", color="#79c0ff")
ax2.grid(axis="y")

ax2_r = ax2.twinx()
ax2_r.plot(x2, p2_ops, color="#f0883e", marker="o", linewidth=2.3, markersize=6, label="GPU Dispatches / Cycle (HCC)")
for xi, op in zip(x2, p2_ops):
    dy = 75 if xi not in (2, 8) else -145
    ax2_r.text(xi, op + dy, f"{op:,}", ha="center", va="bottom", fontsize=7.8, color="#ffa657", fontweight="bold")
ax2_r.set_ylim(650, 2800)
ax2_r.set_ylabel("GPU Dispatches / Cycle (roctracer)", color="#ffa657")
ax2_r.spines["top"].set_visible(False)
ax2.set_title("B. Step Latency & GPU Dispatch Reduction (-51.9% ops/cyc)", fontweight="bold", pad=10)
h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2_r.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d")

# =====================================================================
# PANEL C: 0 -> 63K -> 120K Long-Context Scaling (Wave 14 vs W15 vs W16+Tap)
# =====================================================================
ax3 = axes[1, 0]
ctx_labels = ["d=0\n(ctx=64K)", "63.3K Populated\n(ctx=64K)", "120K Populated\n(ctx=128K)"]
x3 = np.arange(len(ctx_labels))
w3 = 0.24

w14_ctx = [133.72, 107.77, 96.94]
w15_ctx = [w15_s["core_avg_tps"], w15_60["core_avg_tps"], 0.0]
w16_ctx = [w16_s["core_avg_tps"], w16_60["core_avg_tps"], w16_120["core_avg_tps"]]

b14 = ax3.bar(x3 - w3, w14_ctx, width=w3, color="#6e7681", edgecolor="#30363d", label="Wave 14 (DF2-Q6 K=3)")
b15 = ax3.bar(x3[:2],  w15_ctx[:2], width=w3, color="#388bfd", edgecolor="#30363d", label="Wave 15 (DF2-Q6 K=3)")
b16 = ax3.bar(x3 + w3, w16_ctx, width=w3, color="#2ea043", edgecolor="#30363d", label="Wave 16 + Tap/v2 (Q6_K-v2, K=3)")

# Plot 63K K=4 marker on x=1 + w3 to highlight why K=3 wins at long context
ax3.scatter([1 + w3], [w16_60k4["core_avg_tps"]], color="#ff7b72", marker="X", s=85, zorder=5,
            label=f"W16+Tap 63K K=4 ({w16_60k4['core_avg_tps']:.1f} t/s, QSAROWS cliff)")

for b, v in zip(b14, w14_ctx):
    ax3.text(b.get_x() + b.get_width()/2, v + 3.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, color="#8b949e", fontweight="bold")
for b, v in zip(b15, w15_ctx[:2]):
    ax3.text(b.get_x() + b.get_width()/2, v + 3.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, color="#79c0ff", fontweight="bold")
for i, (b, v) in enumerate(zip(b16, w16_ctx)):
    pct = (v / w14_ctx[i] - 1.0) * 100.0
    ax3.text(b.get_x() + b.get_width()/2, v + 3.5, f"{v:.1f}\n(+{pct:.0f}%)", ha="center", va="bottom", fontsize=8.0, color="#56d364", fontweight="bold")

ax3.annotate("K=4 @ 63K: 151.7\n(B=5 falls off QSAROWS)", xy=(1 + w3, w16_60k4["core_avg_tps"]),
             xytext=(1.78, 122), arrowprops=dict(arrowstyle="->", color="#ff7b72", lw=1.3),
             fontsize=7.4, color="#ff7b72", fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.22", fc="#0d1117", ec="#ff7b72", lw=0.8))

ax3.set_xticks(x3)
ax3.set_xticklabels(ctx_labels, fontsize=8.6)
ax3.set_ylim(0, 290)
ax3.set_ylabel("Core 3-Workload Mean (tok/s)")
ax3.set_title("C. Long-Context Scaling (0 → 63K → 120K, 0 GTT Spill)", fontweight="bold", pad=10)
ax3.grid(axis="y")
ax3.legend(loc="upper right", fontsize=7.5, facecolor="#0d1117", edgecolor="#30363d")

# =====================================================================
# PANEL D: Extended 5-Workload Breakdown @ d=0 (Wave 15 vs Wave 16 + Tap/v2)
# =====================================================================
ax4 = axes[1, 1]
wl_keys   = ["coding", "reasoning", "tool_call", "edit_copy", "pt_br"]
wl_labels = ["Coding", "Reasoning", "Tool Call", "Edit/Copy", "PT-BR", "Core 3\nAvg"]
w15_wl = [w15_s["runs"][k]["pred_tps"] for k in wl_keys] + [w15_s["core_avg_tps"]]
w16_wl = [w16_s["runs"][k]["pred_tps"] for k in wl_keys] + [w16_s["core_avg_tps"]]

x4 = np.arange(len(wl_labels))
w4 = 0.35
b4_15 = ax4.bar(x4 - w4/2, w15_wl, width=w4, color="#388bfd", edgecolor="#30363d", label="Wave 15 (9e2f6a1, 163.4 avg)")
b4_16 = ax4.bar(x4 + w4/2, w16_wl, width=w4, color="#f0883e", edgecolor="#30363d", label="Wave 16 + Tap/v2 (244.2 avg, 1.06 tok/J)")

for b, v in zip(b4_15, w15_wl):
    ax4.text(b.get_x() + b.get_width()/2, v + 3.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, color="#79c0ff", fontweight="bold")
for b, v15, v16 in zip(b4_16, w15_wl, w16_wl):
    pct = (v16 / v15 - 1.0) * 100.0
    ax4.text(b.get_x() + b.get_width()/2, v16 + 3.5, f"{v16:.1f}\n(+{pct:.0f}%)", ha="center", va="bottom", fontsize=7.6, color="#ffa657", fontweight="bold")

ax4.set_xticks(x4)
ax4.set_xticklabels(wl_labels, fontsize=8.4)
ax4.set_ylim(0, 358)
ax4.set_ylabel("Decode Throughput (tok/s)")
ax4.set_title("D. Extended 5-Workload Jump @ d=0 (Wave 15 vs. Wave 16 + Tap/v2)", fontweight="bold", pad=10)
ax4.grid(axis="y")
ax4.legend(loc="upper right", fontsize=7.9, facecolor="#0d1117", edgecolor="#30363d")

fig.text(
    0.5, 0.012,
    "*W14 & W15* ran pre-reboot (3160 MHz SCLK / 1349 MHz MCLK); post-reboot Wave 16 + Tap/v2 ran at 2880 MHz SCLK / 1349 MHz MCLK (~211 W, 1.06 tok/J @ d=0, 0.86 tok/J @ 63K, 0.79 tok/J @ 120K).",
    ha="center", fontsize=8.0, color="#8b949e"
)

plt.tight_layout(rect=[0.01, 0.032, 0.99, 0.945])

out_repo = os.path.join(REPO_W16, "wave16_progression_comparison.png")
out_art  = "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/wave16_progression_comparison.png"
for p in (out_repo, out_art):
    if os.path.isdir(os.path.dirname(p)):
        fig.savefig(p, facecolor=fig.get_facecolor())
        print("Saved:", p)
