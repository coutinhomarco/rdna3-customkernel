#!/usr/bin/env python3
import sys
import os
import numpy as np

sys.path.insert(0, "/home/marco/Projects/llama.cpp-rocm/gguf-py")
import gguf

SRC = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/mmproj-F16.gguf"
DST = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/mmproj-Q8_0.gguf"

def main():
    reader = gguf.GGUFReader(SRC)
    writer = gguf.GGUFWriter(DST, arch=reader.get_field("general.architecture").contents())

    # Copy all KV metadata
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        val_type = field.types[0]
        if val_type == gguf.GGUFValueType.ARRAY:
            sub_type = field.types[1]
            arr = field.contents()
            writer.add_array(key, arr)
        elif val_type == gguf.GGUFValueType.STRING:
            writer.add_string(key, field.contents())
        elif val_type == gguf.GGUFValueType.BOOL:
            writer.add_bool(key, field.contents())
        elif val_type == gguf.GGUFValueType.UINT32:
            writer.add_uint32(key, field.contents())
        elif val_type == gguf.GGUFValueType.INT32:
            writer.add_int32(key, field.contents())
        elif val_type == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(key, field.contents())
        elif val_type == gguf.GGUFValueType.UINT64:
            writer.add_uint64(key, field.contents())
        elif val_type == gguf.GGUFValueType.INT64:
            writer.add_int64(key, field.contents())
        elif val_type == gguf.GGUFValueType.FLOAT64:
            writer.add_float64(key, field.contents())

    q_count = 0
    kept_count = 0
    for t in reader.tensors:
        data = t.data
        # Quantize 2D linear weights (exclude conv/patch_embd, pos_embd, norms, biases)
        can_quant = (
            t.name.endswith(".weight")
            and len(t.shape) == 2
            and "patch_embd" not in t.name
            and "position_embd" not in t.name
            and "norm" not in t.name
            and t.shape[0] % 32 == 0
            and t.tensor_type in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.BF16)
        )
        if can_quant:
            f32 = data.astype(np.float32) if t.tensor_type != gguf.GGMLQuantizationType.F32 else data
            qdata = gguf.quants.quantize(f32, gguf.GGMLQuantizationType.Q8_0)
            writer.add_tensor(t.name, qdata, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            q_count += 1
        else:
            writer.add_tensor(t.name, data, raw_dtype=t.tensor_type)
            kept_count += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    src_mb = os.path.getsize(SRC) / (1024**2)
    dst_mb = os.path.getsize(DST) / (1024**2)
    print(f"Converted {SRC} ({src_mb:.1f} MiB) -> {DST} ({dst_mb:.1f} MiB)")
    print(f"Quantized {q_count} tensors to Q8_0, kept {kept_count} tensors.")

if __name__ == "__main__":
    main()
