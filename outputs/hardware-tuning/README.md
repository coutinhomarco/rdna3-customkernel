# RX 7900 XT inference at different LACT settings

The user selects the GPU profile in LACT. The benchmark reads AMDGPU’s effective settings and sensors throughout each run. The reference configuration on this card is 253 W, a maximum memory clock of 1,250 MHz in the driver’s units, and a −40 mV core-voltage offset. The driver reports a 282 W factory PPT cap. [AMDGPU clock and thermal interfaces](https://docs.kernel.org/gpu/amdgpu/thermal.html)

The owner identifies this board as an XFX Speedster MERC RX 7900 XT. The running device reports PCI subsystem `1eae:7905` and VBIOS `113-31TESHBS1-L02`. XFX specifies 20 Gb/s GDDR6 on a 320-bit bus, or 800 GB/s, for both the MERC 310 and Black Edition. Their rated core boost clocks differ. The exact retail SKU has not been identified. The power column records the active firmware’s PPT limit. [XFX MERC 310 specifications](https://helpdesk.xfxforce.com/shop/xfx-speedster-merc310-7900xt) · [XFX Black Edition specifications](https://www.xfxforce.com/shop/xfx-speedster-merc310-7900xt-black-edition)

Every comparison uses the released context-tuned v2 HIP binary with the same target model, DFlash2 draft and four-token draft cap. The 64K and 128K tests start with zero cached tokens and 63,200 and 128,000 input tokens respectively. Each run grades 13 direct answers and checks three 512-token copies. The script compares complete answers and verdicts with the released reference. The hardware settings must match at the start and remain steady through completion. [Serving configuration](../context-tuned-v2/README.md) · [Measurement script](measure.py)

The program samples GPU power, clocks, voltage, utilization and temperatures twice per second. It integrates interpolated power readings within the measured HTTP request intervals. The initial request includes the fresh prompt and its short acknowledgment. Coding and copying use separate sets of requests. Generation tok/s uses server decode timing and excludes the first token; tokens per joule uses delivered tokens over the full requests. The energy estimate covers the GPU power sensor. The host CPU and the rest of the system also consume power.

To repeat the baseline from the repository root, use a new run directory and a shared lock for this GPU. Use the matching AMDGPU device path on the workstation.

```sh
python3 outputs/hardware-tuning/measure.py \
  --launcher outputs/context-tuned-v2/fast-128 --device /sys/class/drm/card1/device \
  --gpu-lock /tmp/rdna3-gpu.lock --out /tmp/rdna3-baseline-64 \
  --window 64 --cap 253 --mem 1250 --offset -40
```

## Power versus memory clock

At 1,275 MHz memory and a −50 mV core offset, raising PPT from 253 W to 282 W increased fresh input throughput by 4.4% at 64K and 4.0% at 128K. Coding generation rose by 2.9% and 3.0%. The GPU delivered 6.5% and 5.8% fewer coding tokens per joule at the higher cap. Each cap has one fresh direct run per window at these settings. Both passed the separate 128K held-out and thinking suites. [Comparisons by setting](comparisons.json)

At 253 W and −50 mV, the memory-clock experiment ran two 64K sessions per setting, in order 1,275, 1,300, 1,300, 1,275 MHz. A separate 128K qualification ran at 1,275 MHz between the first control and the first 1,300 MHz session. All four 64K sessions had 13 identical direct answers and three exact 512-token copies. Rates below pool tokens and server time across sessions.

| Driver memory clock | Fresh input tok/s | Coding tok/s | Copy tok/s | Best streaming median, GB/s |
|---|---:|---:|---:|---:|
| 1,275 MHz | 745.05 | 85.60 | 98.22 | 768.6 |
| 1,300 MHz | 743.38 | 86.15 | 98.70 | 785.6 |

The read-only shader gained 2.2% on the actual 874 MB vocabulary matrix. In serving, the changes were -0.22% for prompt processing, +0.64% for coding and +0.48% for copying. [Pooled and per-session results](memory-comparison.json) · [Recompute from raw samples](memory-comparison.py) · [1,275 MHz streaming samples](tuned-253-64/read-bandwidth.txt) · [1,300 MHz streaming samples](memory-1300-64/read-bandwidth.txt)

## Long-context answer checks

At 282 W, 1,275 MHz memory and a −50 mV offset, the 128K run processed 128,000 uncached prompt tokens and matched all 13 direct answers. It passed 290 primary coding cases, 189 held-out coding cases, all three 512-token copies, the incident handoff and eight thinking-enabled structured questions. With thinking disabled, two of eight structured answers passed, matching the software reference. The held-out run restored the state from that hardware profile’s own fresh prompt. The thinking run started a separate uncached prompt. These checks cover the tested inference workloads. [Direct results](offset-50-128/128-direct.json.gz) · [Held-out answers](offset-50-128/128-holdout.json.gz) · [Thinking answers](offset-50-128/128-thinking.json.gz)

The 253 W profile with the same 1,275 MHz memory and −50 mV offset also passed 189/189 held-out coding cases and 8/8 structured questions with thinking at 128K. All answers matched the reference. [Held-out answers](tuned-253-128/128-holdout.json.gz) · [Thinking answers](tuned-253-128/128-thinking.json.gz)

## Measurements

| Run | PPT cap W | Memory MHz | Offset mV | Fresh input tok/s | Coding tok/s | Copy tok/s | Fresh request W | Coding requests W | Coding tokens/J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [baseline-64](baseline-64/summary.json) | 253 | 1250 | -40 | 736.6 | 84.85 | 97.46 | 252.4 | 245.6 | 0.317 |
| [factory-cap-64](factory-cap-64/summary.json) | 282 | 1250 | -40 | 767.6 | 87.47 | 100.05 | 280.1 | 273.8 | 0.293 |
| [memory-1275-64](memory-1275-64/summary.json) | 282 | 1275 | -40 | 770.3 | 87.87 | 101.02 | 279.6 | 273.6 | 0.294 |
| [memory-1275-repeat-64](memory-1275-repeat-64/summary.json) | 253 | 1275 | -50 | 745.8 | 85.52 | 98.11 | 251.2 | 245.9 | 0.319 |
| [memory-1300-64](memory-1300-64/summary.json) | 253 | 1300 | -50 | 743.4 | 86.16 | 98.60 | 251.1 | 241.6 | 0.327 |
| [memory-1300-repeat-64](memory-1300-repeat-64/summary.json) | 253 | 1300 | -50 | 743.3 | 86.13 | 98.79 | 251.1 | 239.8 | 0.330 |
| [offset-50-128](offset-50-128/summary.json) | 282 | 1275 | -50 | 595.6 | 76.82 | 87.94 | 280.5 | 272.7 | 0.249 |
| [offset-50-64](offset-50-64/summary.json) | 282 | 1275 | -50 | 776.9 | 88.19 | 101.26 | 279.8 | 274.6 | 0.294 |
| [tuned-253-128](tuned-253-128/summary.json) | 253 | 1275 | -50 | 572.6 | 74.55 | 85.37 | 251.6 | 250.1 | 0.265 |
| [tuned-253-64](tuned-253-64/summary.json) | 253 | 1275 | -50 | 744.3 | 85.67 | 98.33 | 252.6 | 250.3 | 0.314 |

Each run directory includes complete answers, request timings, and sampled telemetry. The direct suite also records the known thinking-disabled structured-answer misses.
