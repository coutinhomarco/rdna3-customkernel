"""Repack the local Qwen3.8 DFlash2 GGUF for vLLM's DFlash2 class and GGUF linears."""
import argparse
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np
from safetensors.numpy import save_file

GLOBAL = {
    "enc.output_norm.weight": "hidden_norm.weight",
    "output_norm.weight": "norm.weight",
    "fc.weight": "fc.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
    "selector_successor.weight": "candidate_selector.successor_codebook",
}
LAYER = {
    "attn_conv_base": "attention_conv.base_kernel",
    "attn_conv_proj.weight": "attention_conv.kernel_projection.weight",
    "ffn_conv_base": "mlp_conv.base_kernel",
    "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("gguf", "header", "draft_dir"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--packed-selector", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((args.draft_dir/"config.json").read_text())
    if cfg["architectures"] != ["DFlash2DraftModel"] or not cfg.get("rope_is_neox_style", True):
        raise ValueError("Expected the Qwen3.8-27B-DFlash2 checkpoint with NeoX layout")
    names = dict(GLOBAL)
    for layer in range(cfg["num_hidden_layers"]):
        names.update({f"blk.{layer}.{k}":f"layers.{layer}.{v}" for k,v in LAYER.items()})
    schema = json.loads(args.header.read_text())
    schema.pop("__metadata__",None)
    reader = gguf.GGUFReader(args.gguf)
    if set(names.values()) != set(schema) or set(names) != {t.name for t in reader.tensors}:
        raise ValueError("Checkpoint tensor set mismatch")
    tensors = {}
    audit = []
    for tensor in reader.tensors:
        name = names[tensor.name]
        shape = tuple(map(int,reversed(tensor.shape)))
        if tuple(schema[name]["shape"]) != shape:
            raise ValueError(f"{name} shape {shape} != {schema[name]['shape']}")
        data = tensor.data
        treatment = "copy"
        if args.packed_selector and name.endswith("_codebook"):
            if tensor.tensor_type.name != "Q4_K" or shape[1] != 256:
                raise ValueError(f"Unsupported selector {name}")
            treatment = "packed selector"
        elif name.startswith("candidate_selector."):
            # vLLM's selector indexes dense codebooks and uses a dense projection.
            # Dequantize row groups so temporary memory stays bounded.
            decoded = np.empty(shape,dtype=np.float32)
            for start in range(0,shape[0],2048):
                decoded[start:start+2048] = gguf.dequantize(data[start:start+2048],tensor.tensor_type)
            data = decoded
            treatment = "dequantize for dense selector"
        elif tensor.tensor_type != gguf.GGMLQuantizationType.F32:
            if tensor.tensor_type.name not in ("Q4_K","Q6_K") or not name.endswith(".weight"):
                raise ValueError(f"Unexpected matrix {name} {tensor.tensor_type}")
            tensors[name.removesuffix(".weight")+".weight_type"] = np.array(tensor.tensor_type,dtype=np.int64)
            treatment = "packed GGUF"
        tensors[name] = data
        audit.append(dict(gguf=tensor.name,parameter=name,shape=shape,type=tensor.tensor_type.name,treatment=treatment))
    dest=args.draft_dir/"model.safetensors"
    tmp=dest.with_suffix(".partial")
    save_file(tensors,str(tmp),metadata={"format":"pt"})
    tmp.replace(dest)
    with args.gguf.open("rb") as f:
        source_hash = hashlib.file_digest(f,"sha256").hexdigest()
    (args.draft_dir/"mapping.json").write_text(json.dumps(dict(source_sha256=source_hash,tensors=audit),indent=2)+"\n")
    print(len(audit),dest.stat().st_size,flush=True)
if __name__ == "__main__":
    main()
