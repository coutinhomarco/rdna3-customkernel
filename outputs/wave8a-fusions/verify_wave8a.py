#!/usr/bin/env python3
"""Verify Wave 8A kernels (GGML_RDNA3_IQ3_PANEL, GGML_RDNA3_SWIGLU_EXT, GGML_RDNA3_GDN_SCAN) against Wave 7."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_rdna3
import verify_wave7

WAVE7_FAST = {
    "GGML_RDNA3_ATTN_V7": "1",
    "GGML_RDNA3_PREFILL_TAIL": "1",
}


def main():
    copy_p, _ = bench_rdna3.build_prompt(32000)
    prefix = copy_p[:30000]
    tail_src = Path("/home/marco/Projects/llama-rdna3-work/ggml/src/ggml-cuda/mmvq.cu").read_text()[1000:3000]
    followup = (
        prefix
        + f"\n```\nExtra snippet:\n```cpp\n{tail_src}\n```\n\n"
        + "Write a standalone Python script implementing a quantized Q4_K block encoder/decoder with tests. Clean code only.\n```python\n"
    )

    print("=== Wave 8A Numerical Verification (10K prefix + ~600-tok follow-up + 128-tok greedy decode) ===", flush=True)
    ref = verify_wave7.run_verify("wave7_fast_ref", WAVE7_FAST, prefix, followup, port=18086)
    cands = [
        ("iq3_panel=1",    {**WAVE7_FAST, "GGML_RDNA3_IQ3_PANEL": "1"}),
        ("swiglu_ext=1",   {**WAVE7_FAST, "GGML_RDNA3_SWIGLU_EXT": "1"}),
        ("gdn_scan=1",     {**WAVE7_FAST, "GGML_RDNA3_GDN_SCAN": "1"}),
        ("iq3+swiglu",     {**WAVE7_FAST, "GGML_RDNA3_IQ3_PANEL": "1", "GGML_RDNA3_SWIGLU_EXT": "1"}),
        ("wave8a_full",    {**WAVE7_FAST, "GGML_RDNA3_IQ3_PANEL": "1", "GGML_RDNA3_SWIGLU_EXT": "1", "GGML_RDNA3_GDN_SCAN": "1"}),
    ]
    for name, env in cands:
        res = verify_wave7.run_verify(name, env, prefix, followup, port=18086)
        ex, n, md, same, fd = verify_wave7.compare(ref, res)
        tag = "BIT-EXACT" if (ex == n and md == 0.0 and same) else f"exact={ex}/{n} max|dLP|={md:.6f} same={same} first={fd}"
        print(f"    -> {name:18s}: {tag}", flush=True)


if __name__ == "__main__":
    main()
