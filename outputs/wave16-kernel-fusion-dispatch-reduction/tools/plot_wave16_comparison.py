#!/usr/bin/env python3
"""Generate multi-panel comparison chart of Wave 14 -> Wave 15 -> Wave 16 -> DFlash2 Tap+v2 runs."""
import json, os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_W16 = "/home/marco/Projects/rdna3-customkernel/outputs/wave16-kernel-fusion-dispatch-reduction"
ab = json.load(open(os.path.join(REPO_W16, "data/ab_results.json")))
sw = json.load(open(os.path.join(REPO_W16, "data/tap_v2_sweep.json")))

# Dark clean engineering theme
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
    "font.size": 9.5,
})

fig, axes = plt.subplots(2, 2, figsize=(17, 10.5), dpi=180)
fig.suptitle(
    "AMD RX 7900 XT (gfx1100) — Qwen4-35B-A3B + DFlash2 Optimization Progression (Wave 14 → Wave 16 + Tap/GGUF v2 Fix)",
    fontsize=14, fontweight="bold", y=0.975, color="#f0f6fc"
)

# =====================================================================
# PANEL 1: End-to-End Coding Throughput Progression (tok/s)
# =====================================================================
ax1 = axes[0, 0]
p1_labels = [
    "W14\nBase*", "W15\n3D_on*", "W15\n(stock)", "W16\n4A", "W16\n4B", "W16\n4C",
    "W16\n4D", "W16\n4E", "W16\n4F", "v2 GGUF\n(hc_mean)", "v2+Tap\nK=3 Q6K", "v2+Tap\nK=4 Q8"
]
p1_vals = [
    119.40, 143.61,
    ab["W15_3D_on"]["tok_s"], ab["W16_4A"]["tok_s"], ab["W16_4B"]["tok_s"],
    ab["W16_4C"]["tok_s"], ab["W16_4D"]["tok_s"], ab["W16_4E"]["tok_s"], ab["W16_4F"]["tok_s"],
    sw["2_v2_hc_mean"]["coding"]["tok_s"],
    sw["3_v2_attn_mix"]["coding"]["tok_s"],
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
ax1.text(1.55, 209, "Post-reboot\nstock clocks →", fontsize=7.8, color="#8b949e", va="top")
for b, v in zip(bars1, p1_vals):
    ax1.text(b.get_x() + b.get_width()/2, v + 2.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
ax1.set_xticks(x1)
ax1.set_xticklabels(p1_labels, fontsize=7.8)
ax1.set_ylim(0, 222)
ax1.set_ylabel("Coding Throughput (tok/s)")
ax1.set_title("A. Coding Throughput Progression (n_predict=320, greedy)", fontweight="bold", pad=10)
ax1.grid(axis="y")

# =====================================================================
# PANEL 2: Step Latency (ms) vs. GPU Dispatches / Cycle (roctracer)
# =====================================================================
ax2 = axes[0, 1]
p2_labels = ["W14*", "W15*", "W15\n(stock)", "4A", "4B", "4C", "4D", "4E", "4F", "4F+Tap"]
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
ax2.set_xticklabels(p2_labels, fontsize=8.2)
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
# PANEL 3: Post-Fix n_max Sweep (K = 3..7, Q6_K-v2)
# =====================================================================
ax3 = axes[1, 0]
ks = [3, 4, 5, 6, 7]
k_keys = ["3_v2_attn_mix", "k4_q6k_v2", "k5_q6k_v2", "k6_q6k_v2", "k7_q6k_v2"]
coding_k = [sw[k]["coding"]["tok_s"] for k in k_keys]
reason_k = [sw[k]["reasoning"]["tok_s"] for k in k_keys]
tool_k   = [sw[k]["tool_call"]["tok_s"] for k in k_keys]
mean_k   = [(c + r + t)/3.0 for c, r, t in zip(coding_k, reason_k, tool_k)]

ax3.plot(ks, reason_k, marker="s", linewidth=2.2, color="#3fb950", label="Reasoning")
ax3.plot(ks, mean_k,   marker="D", linewidth=2.6, color="#f0f6fc", linestyle="--", label="3-Workload Mean")
ax3.plot(ks, tool_k,   marker="^", linewidth=2.2, color="#d2a8ff", label="Tool Call")
ax3.plot(ks, coding_k, marker="o", linewidth=2.2, color="#58a6ff", label="Coding")

for i, k in enumerate(ks):
    ax3.text(k, reason_k[i] + 4.5, f"{reason_k[i]:.1f}\n(AL {sw[k_keys[i]]['reasoning']['al']:.2f})", ha="center", va="bottom", fontsize=7.5, color="#56d364")
    ax3.text(k, coding_k[i] - 12.0, f"{coding_k[i]:.1f}", ha="center", va="top", fontsize=7.6, color="#79c0ff", fontweight="bold")
    ax3.text(k, mean_k[i] + 4.5, f"{mean_k[i]:.1f}", ha="center", va="bottom", fontsize=7.6, color="#f0f6fc", fontweight="bold")

ax3.axvspan(2.8, 4.2, color="#238636", alpha=0.12, label="RX 7900 XT Sweet Spot (K=3..4)")
ax3.set_xticks(ks)
ax3.set_xticklabels([f"K={k}\n(B={k+1})" for k in ks], fontsize=8.5)
ax3.set_ylim(145, 295)
ax3.set_ylabel("Throughput (tok/s)")
ax3.set_title("C. Post-Fix n_max Sweep (Q6_K-v2 + attn_mix.cur)", fontweight="bold", pad=10)
ax3.grid(True)
ax3.legend(loc="lower left", fontsize=8.0, ncol=2, facecolor="#0d1117", edgecolor="#30363d")

# =====================================================================
# PANEL 4: Draft Quantization & ngram-mod Comparison (K=3 & K=4)
# =====================================================================
ax4 = axes[1, 1]
q_labels = ["K=3\nQ6_K-v2", "K=4\nQ4_K_M-v2", "K=4\nQ6_K-v2", "K=4\nQ8_0-v2", "K=4\nBF16-v2", "K=4\nngram+Q6K"]
q_keys   = ["3_v2_attn_mix", "k4_Q4_K_M_v2", "k4_q6k_v2", "k4_Q8_0_v2", "k4_BF16_v2", "k4_ngram_q6k"]
q_cod = [sw[k]["coding"]["tok_s"] for k in q_keys]
q_rea = [sw[k]["reasoning"]["tok_s"] for k in q_keys]
q_too = [sw[k]["tool_call"]["tok_s"] for k in q_keys]
q_avg = [(c + r + t)/3.0 for c, r, t in zip(q_cod, q_rea, q_too)]

x4 = np.arange(len(q_labels))
w = 0.20
b_c = ax4.bar(x4 - 1.5*w, q_cod, width=w, color="#58a6ff", label="Coding")
b_r = ax4.bar(x4 - 0.5*w, q_rea, width=w, color="#3fb950", label="Reasoning")
b_t = ax4.bar(x4 + 0.5*w, q_too, width=w, color="#d2a8ff", label="Tool Call")
b_m = ax4.bar(x4 + 1.5*w, q_avg, width=w, color="#f0883e", label="3-Workload Mean")

for b, v in zip(b_m, q_avg):
    ax4.text(b.get_x() + b.get_width()/2 + 0.03, v + 2.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.1, color="#ffa657", fontweight="bold")
for b, v in zip(b_r, q_rea):
    ax4.text(b.get_x() + b.get_width()/2, v + 2.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2, color="#56d364")

ax4.set_xticks(x4)
ax4.set_xticklabels(q_labels, fontsize=8.2)
ax4.set_ylim(140, 285)
ax4.set_ylabel("Throughput (tok/s)")
ax4.set_title("D. Fixed DFlash2-v2 Quantization & Hybrid Comparison", fontweight="bold", pad=10)
ax4.grid(axis="y")
ax4.legend(loc="upper right", fontsize=8.0, ncol=2, facecolor="#0d1117", edgecolor="#30363d")

fig.text(
    0.5, 0.012,
    "*Pre-reboot runs (W14, W15*) ran at 1349 MHz MCLK (~4.75% faster clocks); all other bars measured back-to-back post-reboot at stock 1249 MHz MCLK. "
    "All Wave 16+ runs: 0 eager fallbacks, 0 mid-gen rebuilds, 0 B register spill.",
    ha="center", fontsize=8.2, color="#8b949e"
)

plt.tight_layout(rect=[0.01, 0.032, 0.99, 0.945])

out_repo = os.path.join(REPO_W16, "wave16_progression_comparison.png")
out_art  = "/home/marco/.gemini/antigravity-cli/brain/d90d1e2e-9f06-4e10-80d2-9305e8beaa89/wave16_progression_comparison.png"
for p in (out_repo, out_art):
    if os.path.isdir(os.path.dirname(p)):
        fig.savefig(p, facecolor=fig.get_facecolor())
        print("Saved:", p)
