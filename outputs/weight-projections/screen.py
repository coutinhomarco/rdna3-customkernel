"""Screen HIP projections on real GGUF matrices and check every output against the control."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

SUBSETS = {
    "target": [
        "output.weight", "blk.1.ssm_out.weight", "blk.24.ffn_up.weight",
        "blk.55.ffn_down.weight", "blk.58.ffn_gate.weight", "blk.1.attn_gate.weight",
        "blk.1.attn_qkv.weight", "blk.4.ffn_down.weight", "blk.3.attn_v.weight",
    ],
    "draft": [
        "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.attn_output.weight",
        "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_conv_proj.weight",
        "selector_hidden.weight",
    ],
}
parser = argparse.ArgumentParser(description=__doc__)
for option in ("bench", "control", "candidate", "target", "draft", "out"):
    parser.add_argument("--" + option, type=Path, required=True)
parser.add_argument("--modes", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6, 7, 0, 7, 6, 5, 4, 3, 2, 1, 0])
parser.add_argument("--columns", nargs="+", choices=(4, 5), type=int, default=[4, 5])
parser.add_argument("--subset", choices=("all", "k-five"), default="all")
parser.add_argument("--mode-env", default="GGML_GFX1100_ROWWAVE")
args = parser.parse_args()
if args.modes[0] != 0:
    parser.error("start with a control run (mode 0)")
args.out.mkdir(exist_ok=True, parents=True)
records = []
reference = {}
for run, mode in enumerate(args.modes):
    row = {"mode": mode, "samples": {}}
    lib = (args.control if mode == 0 else args.candidate).resolve()
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(lib), env.get("LD_LIBRARY_PATH")]))
    env[args.mode_env] = str(mode)
    env["LD_PRELOAD"] = os.pathsep.join(filter(None, ["/usr/lib/libjemalloc.so.2", env.get("LD_PRELOAD")]))
    for cols in args.columns:
        for group, model in [("target", args.target), ("draft", args.draft)]:
            name = f"{group}/{cols}"
            output = args.out / "projection.f32"
            names = SUBSETS[group] if args.subset == "k-five" else []
            proc = subprocess.run(
                [args.bench.resolve(), model, output, str(cols), *names],
                env=env, capture_output=True, text=True,
            )
            if proc.returncode:
                raise RuntimeError(proc.stderr)
            tensors = {}
            for line in proc.stdout.splitlines():
                tensor, kind, k, rows, us = line.split()
                tensors[tensor] = dict(kind=kind, k=int(k), rows=int(rows), median_us=float(us))
            expected_bytes = sum(t["rows"] for t in tensors.values()) * cols * 4
            if not tensors or output.stat().st_size != expected_bytes:
                raise ValueError(f"incomplete output for {name}")
            digest = hashlib.sha256(output.read_bytes()).hexdigest()
            reference.setdefault(name, digest)
            row["samples"][name] = dict(output_sha256=digest, identical_to_v2=digest == reference[name], tensors=tensors)
    records.append(row)
    (args.out / "runs.json").write_text(json.dumps(records, indent=2) + "\n")
    if not all(sample["identical_to_v2"] for sample in row["samples"].values()):
        raise ValueError(f"mode {mode} diverged from the control, see runs.json")
    vocab = row["samples"][f"target/{args.columns[-1]}"]["tensors"]["output.weight"]
    print(f"run {run}, mode {mode}, vocabulary projection {vocab['median_us']:.1f} us, outputs match", flush=True)
