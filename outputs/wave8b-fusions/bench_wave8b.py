#!/usr/bin/env python3
"""End-to-end Wave 8B benchmark (no baseline re-run; compares directly against saved wave8a_results.json)."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_wave7


def main():
    p10  = bench_wave7.build_window_prompts(32000, 1450)
    p64  = bench_wave7.build_window_prompts(185000, 1450)
    p128 = bench_wave7.build_window_prompts(372187, 980)

    w8b_exact = {
        "GGML_RDNA3_ATTN_V7": "1",
        "GGML_RDNA3_PREFILL_TAIL": "1",
        "GGML_RDNA3_IQ3_PANEL": "1",
        "GGML_RDNA3_SWIGLU_EXT": "1",
        "GGML_RDNA3_PANEL_OPT": "2",
    }
    w8b_full = {
        **w8b_exact,
        "GGML_RDNA3_ATTN_V7": "5",
        "GGML_RDNA3_GDN_SCAN": "1",
    }

    configs = [
        ("wave8b_exact", w8b_exact),
        ("wave8b_full",  w8b_full),
    ]

    prev = json.loads(Path("/home/marco/.gemini/antigravity-cli/brain/23ade6c3-321a-4463-b8a7-ef9f3b6ec454/scratch/wave8a_results.json").read_text())
    out_path = Path("/home/marco/.gemini/antigravity-cli/brain/23ade6c3-321a-4463-b8a7-ef9f3b6ec454/scratch/wave8b_results.json")
    results = {"10k": {}, "64k": {}, "128k": {}}

    for wname, ctx, ub, prompts in [
        ("10k",  65536, 512, p10),
        ("64k",  65536, 512, p64),
        ("128k", 131072, 256, p128),
    ]:
        print(f"\n=== {wname.upper()} Context (-c {ctx} -ub {ub}, n_predict=384) ===", flush=True)
        # Print saved Wave 7 & Wave 8A lines for instant reference (no re-run!)
        for pname in ["wave7_fast", "wave8a_exact", "wave8a_full"]:
            if pname in prev.get(wname, {}):
                d = prev[wname][pname]
                c, cp, tl = d["cold_code"], d["cached_copy"], d["tail_code"]
                print(
                    f"  [saved] {pname:12s} | VRAM={d['vram_gib']:5.2f} "
                    f"| code1={c['pred_tps']:5.2f} ({c['draft_acc']}/{c['draft_n']}) [{c['sha256']}] "
                    f"| copy={cp['pred_tps']:5.2f} ({cp['draft_acc']}/{cp['draft_n']}) [{cp['sha256']}] "
                    f"| code2={tl['pred_tps']:5.2f} ({tl['draft_acc']}/{tl['draft_n']}) [{tl['sha256']}]",
                    flush=True,
                )
        for cname, env in configs:
            t0 = time.monotonic()
            d = bench_wave7.run_one(cname, ctx, ub, env, prompts, 384, port=18088)
            dt = time.monotonic() - t0
            results[wname][cname] = d
            out_path.write_text(json.dumps(results, indent=2))
            c, cp, tl = d["cold_code"], d["cached_copy"], d["tail_code"]
            print(
                f"  [new]   {cname:12s} | VRAM={d['vram_gib']:5.2f} "
                f"| code1={c['pred_tps']:5.2f} ({c['draft_acc']}/{c['draft_n']}) [{c['sha256']}] "
                f"| copy={cp['pred_tps']:5.2f} ({cp['draft_acc']}/{cp['draft_n']}) [{cp['sha256']}] "
                f"| code2={tl['pred_tps']:5.2f} ({tl['draft_acc']}/{tl['draft_n']}) [{tl['sha256']}] ({dt:5.1f}s)",
                flush=True,
            )

    print(f"\nSaved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
