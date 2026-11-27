#!/usr/bin/env python3
"""Final verified Wave 7 benchmark at 64K and 128K: Wave 6 vs Wave 7 Exact (0-ULP) vs Wave 7 Fast (v7=1 + tail=1)."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_wave7
import bench_128k
import bench_rdna3


def main():
    # 64K (~56K prompt, tail ~1069 = 2x512 + 45 partial tail!)
    p64 = bench_wave7.build_window_prompts(185000, 1450)
    # 128K (123,324 prompt, tail ~590 = 2x256 + ~78 partial tail!)
    p128 = bench_wave7.build_window_prompts(372187, 980)

    configs = [
        ("wave6",        {}),
        ("wave7_exact",  {"GGML_RDNA3_ATTN_V7": "4"}),
        ("wave7_fast",   {"GGML_RDNA3_ATTN_V7": "1", "GGML_RDNA3_PREFILL_TAIL": "1"}),
    ]

    out_path = Path("/home/marco/.gemini/antigravity-cli/brain/23ade6c3-321a-4463-b8a7-ef9f3b6ec454/scratch/wave7_final_results.json")
    results = {"64k": {}, "128k": {}}

    for wname, ctx, ub, prompts in [("64k", 65536, 512, p64), ("128k", 131072, 256, p128)]:
        print(f"\n=== {wname.upper()} Context (-c {ctx} -ub {ub}, n_predict=384) ===", flush=True)
        for cname, env in configs:
            t0 = time.monotonic()
            d = bench_wave7.run_one(cname, ctx, ub, env, prompts, 384, port=18087)
            dt = time.monotonic() - t0
            results[wname][cname] = d
            out_path.write_text(json.dumps(results, indent=2))
            c, cp, tl = d["cold_code"], d["cached_copy"], d["tail_code"]
            print(
                f"  {cname:14s} ({dt:5.1f}s) | VRAM={d['vram_gib']:5.2f} "
                f"| cold_pf={c['prompt_tps']:6.2f} (n={c['prompt_n']}) "
                f"| code1={c['pred_tps']:5.2f} ({c['draft_acc']}/{c['draft_n']}) [{c['sha256']}] "
                f"| copy_pf={cp['prompt_tps']:6.2f} (n={cp['prompt_n']}) "
                f"| copy={cp['pred_tps']:5.2f} ({cp['draft_acc']}/{cp['draft_n']}) [{cp['sha256']}] "
                f"| tail_pf={tl['prompt_tps']:6.2f} (n={tl['prompt_n']}, {tl['prompt_ms']:.0f}ms) "
                f"| code2={tl['pred_tps']:5.2f} ({tl['draft_acc']}/{tl['draft_n']}) [{tl['sha256']}]",
                flush=True,
            )

    print(f"\nSaved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
