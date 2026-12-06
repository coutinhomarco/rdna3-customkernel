#!/usr/bin/env python3
"""Extract & dequantize frozen target token_embd.weight (Q5_K) and output.weight (Q6_K)
from Qwen4-35B-A3B-UD-IQ3_S GGUF into BF16 uint16 .npy caches for PyTorch DFlash2 parity & training."""
import os
import sys
import time
import numpy as np

sys.path.insert(0, "/home/marco/Projects/llama.cpp-rocm/gguf-py")
import gguf

TARGET_GGUF = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
OUT_DIR = "/home/marco/Projects/dflash2-train/cache"


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> bfloat16 stored as uint16."""
    u32 = arr.astype(np.float32, copy=False).view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    reader = gguf.GGUFReader(TARGET_GGUF, "r")
    want = {"token_embd.weight": "token_embd_bf16.npy", "output.weight": "lm_head_bf16.npy"}
    for t in reader.tensors:
        if t.name not in want:
            continue
        ts = time.time()
        print(f"Dequantizing {t.name} shape={tuple(t.shape)} type={t.tensor_type} ...")
        # gguf.dequantize takes raw data array + tensor_type; returns [n_rows, n_cols] = [248320, 2048]
        f32 = gguf.dequantize(t.data, t.tensor_type)
        assert f32.shape == (248320, 2048), f"Unexpected shape: {f32.shape}"
        assert np.isfinite(f32).all(), f"Non-finite values in {t.name}"
        print(
            f"  dequantized in {time.time() - ts:.1f}s | shape={f32.shape} "
            f"min={f32.min():.4f} max={f32.max():.4f} std={f32.std():.4f}"
        )
        bf16_u16 = f32_to_bf16_u16(f32)
        out_path = os.path.join(OUT_DIR, want[t.name])
        np.save(out_path, bf16_u16)
        print(f"  saved {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB)")
    print(f"All done in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
