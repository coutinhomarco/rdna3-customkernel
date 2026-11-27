#!/usr/bin/env python3
"""End-to-end Wave 8A benchmark: Wave 7 Fast vs Wave 8A (IQ3_PANEL + SWIGLU_EXT + GDN_SCAN) at 10K, 64K, and 128K."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_wave7


def main():
    # 10K (~10K prompt), 64K (~56K prompt), 128K (123,324 prompt)
    p10  = bench_wave7.build_window_prompts(32000, 1450)
    p64  = bench_wave7.build_window_prompts(185000, 1450)
    p128 = bench_wave7.build_window_prompts(372187, 980)

    w7_fast = {"GGML_RDNA3_ATTN_V7": "1", "GGML_RDNA3_PREFILL_TAIL": "1"}
    w8a_exact = {
        **w7_fast,
        "GGML_RDNA3_IQ3_PANEL": "1",
        "GGML_RDNA3_SWIGLU_EXT": "1",
    }
    w8a_full = {
        **w8a_exact,
        "GGML_RDNA3_GDN_SCAN": "1",
    }

    configs = [
        ("wave7_fast",   w7_fast),
        ("wave8a_exact", w8a_exact),
        ("wave8a_full",  w8a_full),
    ]

    out_path = Path("/home/marco/.gemini/antigravity-cli/brain/23ade6c3-321a-4463-b8a7-ef9f3b6ec454/scratch/wave8a_results.json")
    results = {"10k": {}, "64k": {}, "128k": {}}

    for wname, ctx, ub, prompts in [
        ("10k",  65536, 512, p10),
        ("64k",  65536, 512, p64),
        ("128k", 131072, 256, p128),
    ]:
        print(f"\n=== {wname.upper()} Context (-c {ctx} -ub {ub}, n_predict=384) ===", flush=True)
        for cname, env in configs:
            t0 = time.monotonic()
            d = bench_wave7.run_one(cname, ctx, ub, env, prompts, 384, port=18088)
            dt = time.monotonic() - t0
            results[wname][cname] = d
            out_path.write_text(json.dumps(results, indent=2))
            c, cp, tl = d["cold_code"], d["cached_copy"], d["tail_code"]
            print(
                f"  {cname:12s} ({dt:5.1f}s) | VRAM={d['vram_gib']:5.2f} "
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
