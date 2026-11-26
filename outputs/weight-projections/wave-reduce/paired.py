"""Run counterbalanced, uninstrumented decode trials with the same HIP library."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("launcher", "states", "out", "lock"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--mask", type=int, choices=range(1, 8), default=7)
    parser.add_argument("--mode-env", choices=("GGML_RDNA3_WAVE_REDUCE", "GGML_RDNA3_SCORE", "GGML_RDNA3_CONV_CONCAT", "LLAMA_SHARE_RS_SLOTS"), default="GGML_RDNA3_WAVE_REDUCE")
    args = parser.parse_args()
    launcher = args.launcher.resolve()
    library = launcher.parent / "runtime/libggml-hip.so.1.0.0"
    binary = digest(library)
    modes = (0, args.mask, args.mask, 0)
    benchmark = Path(__file__).resolve().parents[2] / "context-tuned/benchmark.py"
    env = {k: v for k, v in os.environ.items() if not k.startswith("GGML_RDNA3_")}
    for window, order in ((64, modes), (128, (args.mask, 0, 0, args.mask))):
        for index, mode in enumerate(order):
            out = args.out / f"{window}-{index}-{mode}"
            state = (args.states / f"context-tuned-{window}-direct-own.bin").resolve()
            result = out / f"{window}-paired.json"
            receipt = out / "identity.json"
            identity = dict(window=window, mode=mode, index=index, hip_sha256=binary,
                            launcher_sha256=digest(launcher), state=str(state))
            if args.mode_env != "GGML_RDNA3_WAVE_REDUCE":
                identity["mode_env"] = args.mode_env
            if args.mode_env == "LLAMA_SHARE_RS_SLOTS":
                identity["llama_sha256"] = digest(launcher.parent / "runtime/libllama.so.1.0.0")
            if not receipt.exists():
                if result.exists():
                    raise RuntimeError(f"Unrecorded result at {result}")
                with args.lock.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    subprocess.run([sys.executable, "-B", benchmark, "--launcher", launcher,
                                    "--out", out, "--state", state, "--window", str(window),
                                    "--phase", "paired"], check=True,
                                   env={**env, args.mode_env: str(mode)})
                identity["result_sha256"] = digest(result)
                receipt.write_text(json.dumps(identity, indent=2) + "\n")
            else:
                identity["result_sha256"] = digest(result)
                if json.loads(receipt.read_text()) != identity:
                    raise RuntimeError(f"Checkpoint mismatch at {out}")
            run = json.loads(result.read_text())
            assert len(run["tasks"]) == 4 and sum(t["verdict"]["passed_cases"] for t in run["tasks"]) == 290
            assert len(run["copy"]["runs"]) == 3 and all(r["exact_source_prefix"] and r["timings"]["predicted_n"] == 512 for r in run["copy"]["runs"])
            assert len(run["probs"]) == 4 and all(len(rows) == 48 and all(len(token["top"]) == 5 for token in rows) for rows in run["probs"].values())
            print(window, index, mode, "passed", flush=True)

if __name__ == "__main__":
    main()
