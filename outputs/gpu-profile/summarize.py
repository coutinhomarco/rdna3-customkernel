"""Sum HIP event time by kernel family and quantized weight type."""
import argparse
import collections
import json
import re
from pathlib import Path

TYPES = {2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K",
         11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
         19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS"}

def category(symbol):
    if "fused_iq4_swiglu" in symbol:
        return "Fused IQ4_XS gate, up and SwiGLU"
    if "cooperative_merge" in symbol:
        return "Native attention merge"
    if "act_panel" in symbol and "L3dotI" in symbol:
        return "Quantized weight matvec"
    if "act_panel" in symbol and "L4pack" in symbol:
        return "Q8 activation quantization"
    if "mul_mat_vec_q" in symbol or ("rowwave" in symbol and "project" in symbol):
        return "Quantized weight matvec"
    if "RdnaAttention" in symbol:
        return "Native attention"
    if "mergeI" in symbol and "GLOBAL__N" in symbol:
        return "Native attention merge"
    if "quantize_q8_1" in symbol:
        return "Q8 activation quantization"
    if "rdna_gate" in symbol and "softplus_gate" in symbol:
        return "State-space softplus gate"
    if "rms_norm" in symbol or ("rdna_rms" in symbol and "weighted_rms" in symbol):
        return "RMSNorm"
    if "k_bin_bcast" in symbol:
        return "Elementwise binary operations"
    if "unary_" in symbol or "scale_f32" in symbol:
        return "Activations and scaling"
    if any(k in symbol for k in ("k_get_rows", "k_set_rows", "concat_", "conv_concatI", "cpy_scalar", "pad_f32")):
        return "Row gathers, scatters, copies and concatenation"
    if "gated_delta" in symbol or "ssm_conv" in symbol:
        return "Gated delta and state-space convolution"
    if "top_k_radix" in symbol:
        return "Draft top-k"
    if "flash_attn" in symbol:
        return "Other attention"
    return "Other kernels"

def totals(path):
    families = collections.defaultdict(float)
    types = collections.defaultdict(float)
    specializations = collections.defaultdict(float)
    symbols = {}
    launches = 0
    for line in path.read_text().splitlines():
        duration, _, _, symbol, *_ = line.split()
        ms = float(duration)
        launches += 1
        item = symbols.setdefault(symbol, {"calls": 0, "ms": 0.0})
        item["ms"] += ms
        item["calls"] += 1
        group = category(symbol)
        families[group] += ms
        if group == "Quantized weight matvec":
            if "act_panel" in symbol:
                found = re.search(r'L3dotILi(\d+)E', symbol)
                if not found:
                    raise ValueError(f"Unrecognized IQ4_XS kernel {symbol}")
                types["IQ4_XS"] += ms
                specializations[f"IQ4_XS, {found[1]} columns, packed activations"] += ms
                continue
            match = re.search(r'L9ggml_type(\d+)ELi(\d+)E', symbol)
            if not match:
                raise ValueError(f"Unrecognized weight kernel {symbol}")
            type_id, columns = map(int, match.groups())
            name = TYPES[type_id]
            types[name] += ms
            tag = "v3 custom" if "rowwave" in symbol else "ggml"
            specializations[f"{name}, {columns} columns, {tag}"] += ms
    return dict(launches=launches, total_ms=sum(families.values()), family_ms=dict(families),
                weight_type_ms=dict(types), weight_specialization_ms=dict(specializations), symbols=symbols)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(totals(args.trace), indent=2) + "\n")
