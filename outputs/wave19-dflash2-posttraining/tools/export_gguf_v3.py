#!/usr/bin/env python3
"""Export a post-trained DFlash2 safetensors checkpoint to GGUF BF16 (v3) and quantize to Q6_K-v3."""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import numpy as np

sys.path.insert(0, "/home/marco/Projects/llama.cpp-rocm/gguf-py")
import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, GGUFValueType

CONFIG_JSON = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-DFlash2/config.json"
TARGET_GGUF = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
QUANTIZE_BIN = "/home/marco/Projects/llama.cpp-rocm/build/bin/llama-quantize"


def bf16_to_f32(raw_bytes: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def copy_tokenizer_kv(writer: GGUFWriter, target_path: str, mask_token_id: int) -> None:
    reader = GGUFReader(target_path, "r")
    for k, field in reader.fields.items():
        if not k.startswith("tokenizer."):
            continue
        if k in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges"):
            writer.add_array(k, field.contents())
        elif k == "tokenizer.ggml.token_type":
            writer.add_array(k, [int(x) for x in field.contents()])
        elif k == "tokenizer.ggml.scores":
            writer.add_array(k, [float(x) for x in field.contents()])
        else:
            vtype = field.types[0]
            val = field.contents()
            if vtype == GGUFValueType.STRING:
                writer.add_string(k, str(val))
            elif vtype == GGUFValueType.UINT32:
                writer.add_uint32(k, int(val))
            elif vtype == GGUFValueType.INT32:
                writer.add_int32(k, int(val))
            elif vtype == GGUFValueType.BOOL:
                writer.add_bool(k, bool(val))
            elif vtype == GGUFValueType.FLOAT32:
                writer.add_float32(k, float(val))
            else:
                raise ValueError(f"Unhandled tokenizer KV {k}: {field.types}")
    writer.add_uint32("tokenizer.ggml.mask_token_id", mask_token_id)


def map_tensor_name(st_name: str) -> tuple[str, bool]:
    static_map = {
        "fc.weight": ("fc.weight", False),
        "hidden_norm.weight": ("enc.output_norm.weight", True),
        "norm.weight": ("output_norm.weight", True),
        "candidate_selector.hidden_projection.weight": ("selector_hidden.weight", False),
        "candidate_selector.predecessor_codebook": ("selector_predecessor.weight", False),
        "candidate_selector.successor_codebook": ("selector_successor.weight", False),
    }
    if st_name in static_map:
        return static_map[st_name]
    parts = st_name.split(".")
    il = int(parts[1])
    rest = ".".join(parts[2:])
    layer_map = {
        "input_layernorm.weight": (f"blk.{il}.attn_norm.weight", True),
        "post_attention_layernorm.weight": (f"blk.{il}.ffn_norm.weight", True),
        "self_attn.q_proj.weight": (f"blk.{il}.attn_q.weight", False),
        "self_attn.k_proj.weight": (f"blk.{il}.attn_k.weight", False),
        "self_attn.v_proj.weight": (f"blk.{il}.attn_v.weight", False),
        "self_attn.o_proj.weight": (f"blk.{il}.attn_output.weight", False),
        "self_attn.q_norm.weight": (f"blk.{il}.attn_q_norm.weight", True),
        "self_attn.k_norm.weight": (f"blk.{il}.attn_k_norm.weight", True),
        "mlp.gate_proj.weight": (f"blk.{il}.ffn_gate.weight", False),
        "mlp.up_proj.weight": (f"blk.{il}.ffn_up.weight", False),
        "mlp.down_proj.weight": (f"blk.{il}.ffn_down.weight", False),
        "attention_conv.base_kernel": (f"blk.{il}.attn_conv_base", True),
        "attention_conv.kernel_projection.weight": (f"blk.{il}.attn_conv_proj.weight", False),
        "mlp_conv.base_kernel": (f"blk.{il}.ffn_conv_base", True),
        "mlp_conv.kernel_projection.weight": (f"blk.{il}.ffn_conv_proj.weight", False),
    }
    return layer_map[rest]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--safetensors", required=True)
    ap.add_argument("--out-bf16", required=True)
    ap.add_argument("--out-quant", default="")
    ap.add_argument("--quant-type", default="Q6_K")
    args = ap.parse_args()

    cfg = json.load(open(CONFIG_JSON))
    dcfg = cfg["dflash_config"]

    writer = GGUFWriter(args.out_bf16, "dflash")
    writer.add_type("model")
    writer.add_name("Qwen4-35B-A3B-DFlash2-v3")
    writer.add_uint32("dflash.block_count", cfg["num_hidden_layers"])
    writer.add_uint32("dflash.context_length", int(cfg.get("max_position_embeddings", 262144)))
    writer.add_uint32("dflash.embedding_length", cfg["hidden_size"])
    writer.add_uint32("dflash.feed_forward_length", cfg["intermediate_size"])
    writer.add_uint32("dflash.attention.head_count", cfg["num_attention_heads"])
    writer.add_uint32("dflash.attention.head_count_kv", cfg["num_key_value_heads"])
    writer.add_bool("dflash.attention.causal", bool(cfg.get("is_causal", True)))
    writer.add_float32("dflash.rope.freq_base", float(cfg["rope_theta"]))
    writer.add_uint32("dflash.rope.dimension_count", int(cfg["head_dim"] * cfg.get("partial_rotary_factor", 1.0)))
    writer.add_array("dflash.rope.dimension_sections", [cfg["head_dim"] // 2, 0, 0, 0])
    writer.add_float32("dflash.attention.layer_norm_rms_epsilon", float(cfg["rms_norm_eps"]))
    writer.add_uint32("dflash.attention.key_length", cfg["head_dim"])
    writer.add_uint32("dflash.attention.value_length", cfg["head_dim"])
    writer.add_uint32("dflash.block_size", dcfg["block_size"])
    writer.add_uint32("dflash.conv_kernel_size", dcfg["conv_kernel_size"])
    writer.add_uint32("dflash.conv_group_size", dcfg["conv_group_size"])
    writer.add_uint32("dflash.selector_rank", dcfg["selector_rank"])
    writer.add_uint32("dflash.selector_top_k", dcfg["selector_top_k"])
    if dcfg.get("output_multiplier") is not None:
        writer.add_float32("dflash.logit_scale", float(dcfg["output_multiplier"]))
    writer.add_array("dflash.target_layers", [int(x) + 1 for x in dcfg["target_layer_ids"]])
    writer.add_uint32("dflash.attention.sliding_window", cfg["sliding_window"])
    writer.add_array("dflash.attention.sliding_window_pattern", [True] * cfg["num_hidden_layers"])
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)

    copy_tokenizer_kv(writer, TARGET_GGUF, int(dcfg["mask_token_id"]))

    with open(args.safetensors, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        data_base = 8 + hdr_len
        for st_name in sorted(hdr.keys()):
            if st_name == "__metadata__":
                continue
            info = hdr[st_name]
            shape = tuple(info["shape"])
            start, end = info["data_offsets"]
            f.seek(data_base + start)
            raw = f.read(end - start)
            gguf_name, keep_f32 = map_tensor_name(st_name)
            if keep_f32:
                arr = bf16_to_f32(raw, shape)
                qtype = GGMLQuantizationType.F32
            else:
                arr = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                qtype = GGMLQuantizationType.BF16
            writer.add_tensor(gguf_name, arr, raw_dtype=qtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Wrote BF16 GGUF: {args.out_bf16} ({os.path.getsize(args.out_bf16)/1e6:.1f} MB)")

    if args.out_quant:
        subprocess.run([QUANTIZE_BIN, args.out_bf16, args.out_quant, args.quant_type], check=True)
        print(f"Wrote quantized GGUF: {args.out_quant} ({os.path.getsize(args.out_quant)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
