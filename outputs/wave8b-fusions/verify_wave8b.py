#!/usr/bin/env python3
"""Verify Wave 8B (unblocked 18 mixed SwiGLU layers, PANEL_OPT=2 dot_v8, ATTN_V7=5 NT+tps20) against Wave 7 Fast."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_rdna3
import verify_wave7

W7 = {"GGML_RDNA3_ATTN_V7": "1", "GGML_RDNA3_PREFILL_TAIL": "1"}


def main():
    copy_p, _ = bench_rdna3.build_prompt(32000)
    prefix = copy_p[:30000]
    tail_src = Path("/home/marco/Projects/llama-rdna3-work/ggml/src/ggml-cuda/mmvq.cu").read_text()[1000:3000]
    followup = (
        prefix
        + f"\n```\nExtra snippet:\n```cpp\n{tail_src}\n```\n\n"
        + "Write a standalone Python script implementing a quantized Q4_K block encoder/decoder with tests. Clean code only.\n```python\n"
    )

    print("=== Wave 8B Numerical Verification (10K prefix + 814-tok follow-up + 128-tok greedy decode) ===", flush=True)
    ref = verify_wave7.run_verify("wave7_fast_ref", W7, prefix, followup, port=18086)
    cands = [
        ("8b_mixed_swiglu", {**W7, "GGML_RDNA3_IQ3_PANEL": "1", "GGML_RDNA3_SWIGLU_EXT": "1"}),
        ("8b_panel_opt2",   {**W7, "GGML_RDNA3_IQ3_PANEL": "1", "GGML_RDNA3_SWIGLU_EXT": "1", "GGML_RDNA3_PANEL_OPT": "2"}),
        ("8b_attn_v7_5",    {"GGML_RDNA3_ATTN_V7": "5", "GGML_RDNA3_PREFILL_TAIL": "1", "GGML_RDNA3_IQ3_PANEL": "1", "GGML_RDNA3_SWIGLU_EXT": "1", "GGML_RDNA3_PANEL_OPT": "2"}),
    ]
    for name, env in cands:
        res = verify_wave7.run_verify(name, env, prefix, followup, port=18086)
        ex, n, md, same, fd = verify_wave7.compare(ref, res)
        tag = "BIT-EXACT" if (ex == n and md == 0.0 and same) else f"exact={ex}/{n} max|dLP|={md:.6f} same={same} first={fd}"
        print(f"    -> {name:18s}: {tag}", flush=True)


if __name__ == "__main__":
    main()
