# Fresh prompt speed by input position

Each row gives input tokens per second in that part of the project prompt. At a given window all three builds received identical text with zero cached tokens. Vulkan is the original fast-128 profile. HIP v1 is the released context-tuned build. HIP v2 adds the weighted RMSNorm and state-space gate specializations for decode. The 64K and 128K HIP launchers select prompt microbatches of 512 and 256 respectively. [Elapsed seconds and server counters](results.json)

| Window | Input token positions | Original Vulkan tok/s | HIP v1 tok/s | HIP v2 tok/s |
|---|---|---:|---:|---:|
| 64K | 0–16,384 | 694.8 | 897.3 | 892.4 |
| 64K | 16,384–32,768 | 503.0 | 768.5 | 762.4 |
| 64K | 32,768–49,152 | 396.4 | 683.5 | 680.7 |
| 64K | 49,152–63,200 | 323.5 | 592.7 | 590.8 |
| 128K | 0–16,384 | 701.4 | 836.8 | 825.4 |
| 128K | 16,384–32,768 | 506.9 | 728.8 | 719.5 |
| 128K | 32,768–49,152 | 398.2 | 647.8 | 641.3 |
| 128K | 49,152–65,536 | 325.2 | 583.1 | 578.3 |
| 128K | 65,536–81,920 | 276.4 | 530.2 | 526.5 |
| 128K | 81,920–98,304 | 240.2 | 486.2 | 484.0 |
| 128K | 98,304–114,688 | 213.1 | 448.9 | 447.5 |
| 128K | 114,688–128,000 | 188.6 | 412.6 | 409.3 |

To reproduce an interval, subtract its start from its end in both processed tokens and elapsed seconds, then divide the token difference by the time difference. Interior boundaries use the long request’s server progress messages, which record cumulative elapsed time to 0.01 seconds. The last boundary uses the request’s final API prompt time. Each build had one fresh direct run at each window. [Fresh-prompt benchmark](../../context-tuned/README.md#reproduce) · [Source and quality checks](../README.md)
