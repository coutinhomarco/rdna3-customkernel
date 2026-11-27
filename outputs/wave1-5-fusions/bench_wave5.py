#!/usr/bin/env python3
"""Counterbalanced A/B/C/C/B/A benchmark: Control vs Wave 4 vs Wave 5 (10K & 54K)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_rdna3

WAVE4_ENV = {
    "GGML_RDNA3_ACT_CACHE": "1",
    "GGML_RDNA3_ADD_RMS": "2",
    "GGML_RDNA3_CONV_NORM": "1",
    "GGML_RDNA3_GDN_AB": "1",
    "GGML_RDNA3_GLU_Q8": "1",
    "GGML_RDNA3_GDN_OUT": "1",
    "GGML_RDNA3_ATTN_FUSE": "1",
    "GGML_RDNA3_ROWWAVE_EXT": "1",
}

WAVE5_ENV = {
    **WAVE4_ENV,
    "GGML_RDNA3_GDN_STATE": "1",
    "GGML_RDNA3_CONV_SUPER": "1",
    "GGML_RDNA3_QK_FUSE": "1",
}

def main():
    print("=== 10K Counterbalanced Benchmark (HIP Graphs ON, n_predict=384) ===", flush=True)
    order = [
        ("control", {}),
        ("wave4", WAVE4_ENV),
        ("wave5", WAVE5_ENV),
        ("wave5", WAVE5_ENV),
        ("wave4", WAVE4_ENV),
        ("control", {}),
    ]
    res10k = []
    for idx, (name, envs) in enumerate(order, 1):
        d = bench_rdna3.run_trial(bench_rdna3.BUILD_BIN, 18080, 65536, 512, envs, 32000, 384)
        d["name"] = name
        d["run"] = idx
        res10k.append(d)
        c, cc, cd = d["cold_copy"], d["cached_copy"], d["cached_code"]
        print(
            f"[{idx}/6] {name:8s} | prefill={c['prompt_tps']:7.2f} "
            f"| cold_copy={c['pred_tps']:6.2f} [{c['sha256']}] "
            f"| copy={cc['pred_tps']:6.2f} [{cc['sha256']}] "
            f"| code={cd['pred_tps']:6.2f} [{cd['sha256']}]",
            flush=True,
        )

    print("\n--- 10K Paired Means ---", flush=True)
    means = {}
    for name in ("control", "wave4", "wave5"):
        rows = [r for r in res10k if r["name"] == name]
        means[name] = {
            k: sum(r[k]["pred_tps"] for r in rows) / len(rows)
            for k in ("cold_copy", "cached_copy", "cached_code")
        }
        means[name]["prefill"] = sum(r["cold_copy"]["prompt_tps"] for r in rows) / len(rows)
    base = means["control"]
    for name in ("control", "wave4", "wave5"):
        m = means[name]
        print(
            f"  {name:8s} | prefill={m['prefill']:7.2f} "
            f"| cold_copy={m['cold_copy']:6.2f} ({(m['cold_copy']/base['cold_copy']-1)*100:+5.2f}%) "
            f"| copy={m['cached_copy']:6.2f} ({(m['cached_copy']/base['cached_copy']-1)*100:+5.2f}%) "
            f"| code={m['cached_code']:6.2f} ({(m['cached_code']/base['cached_code']-1)*100:+5.2f}%)",
            flush=True,
        )

    print("\n=== 54K Paired Benchmark (HIP Graphs ON, n_predict=384) ===", flush=True)
    src = ""
    for fn in ["ggml-cuda.cu", "mmq.cuh", "mmvq.cu", "fattn-tile.cuh"]:
        src += Path("/home/marco/Projects/llama-rdna3-work/ggml/src/ggml-cuda/" + fn).read_text() + "\n"
    chunk = src[:185000]
    snip = chunk[4000:6600]
    def bp54(_):
        fence = "`" * 3
        copy_p = (
            f"Below is a C++/CUDA codebase excerpt.\n\n{fence}cpp\n{chunk}\n{fence}\n\n"
            f"Repeat the following exact block verbatim, starting immediately with the first character and no commentary:\n{fence}cpp\n{snip[:120]}"
        )
        code_p = (
            f"Below is a C++/CUDA codebase excerpt.\n\n{fence}cpp\n{chunk}\n{fence}\n\n"
            "Write a standalone Python script implementing a quantized Q4_K block encoder/decoder with unit tests. Clean code only."
        )
        return copy_p, code_p
    bench_rdna3.build_prompt = bp54

    res54k = []
    for name, envs in [("control-54k", {}), ("wave5-54k", WAVE5_ENV)]:
        d = bench_rdna3.run_trial(bench_rdna3.BUILD_BIN, 18080, 65536, 512, envs, 0, 384)
        d["name"] = name
        res54k.append(d)
        c, cc, cd = d["cold_copy"], d["cached_copy"], d["cached_code"]
        print(
            f"  {name:12s} | prompt_n={c['prompt_n']} prefill={c['prompt_tps']:7.2f} "
            f"| code={cd['pred_tps']:6.2f} (n={cd['pred_n']}) [{cd['sha256']}]",
            flush=True,
        )

    out_path = Path("/home/marco/.gemini/antigravity-cli/brain/23ade6c3-321a-4463-b8a7-ef9f3b6ec454/scratch/wave5_results.json")
    out_path.write_text(json.dumps({"bench_10k": res10k, "means_10k": means, "bench_54k": res54k}, indent=2))
    print(f"\nSaved to {out_path}", flush=True)

if __name__ == "__main__":
    main()
