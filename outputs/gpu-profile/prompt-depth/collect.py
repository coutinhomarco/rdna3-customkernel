"""Compare two equal spans of one progressively evaluated, uncached 128K input."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / "vulkan-fast-128/bench"))
from fixture import snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("launcher", "interposer", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--port", type=int, default=18759)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    gate, events = out / "gate", out / "events.tsv"

    def post(path, data=None):
        body = None if data is None else json.dumps(data).encode()
        with urlopen(Request(f"http://127.0.0.1:{args.port}/{path}", body,
                             {"Content-Type": "application/json"}), timeout=1200) as r:
            return json.load(r)

    @contextmanager
    def capture(label):
        if label:
            if events.exists():
                raise ValueError("Previous capture still present")
            gate.touch()
        try:
            yield
        finally:
            gate.unlink(missing_ok=True)
        if label:
            events.rename(out / (label + ".tsv"))

    env = dict(os.environ, LD_PRELOAD=str(args.interposer.resolve()),
               PREFILL_TRACE_GATE=str(gate), PREFILL_TRACE_FILE=str(events),
               GGML_CUDA_DISABLE_GRAPHS="1")
    text = snapshot(1324, 453)
    assert hashlib.sha256(text.encode()).hexdigest() == "05d5425aab0f70d82384f84db796d87023f2c66a23601d0fecc20c615df565f9"
    with (out / "server.log").open("w") as log:
        proc = subprocess.Popen([args.launcher.resolve(), "--ctx-size", "131072",
                                 "--port", str(args.port)], env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    raise RuntimeError("Server exited")
                try:
                    if post("health")["status"] == "ok":
                        break
                except URLError:
                    time.sleep(.2)
            else:
                raise TimeoutError("Server startup")
            ids = post("tokenize", {"content": text, "add_special": True})["tokens"]
            results = []
            previous = 0
            for depth, label in [(8192, None), (9728, "early"), (122880, None), (124416, "late")]:
                assert len(ids) >= depth
                with capture(label):
                    r = post("completion", {"prompt": ids[:depth], "id_slot": 0, "n_predict": 1,
                                             "temperature": 0, "seed": 42, "cache_prompt": True})
                t = r["timings"]
                assert t["prompt_n"] + t["cache_n"] == depth and t["predicted_n"] == 1, t
                assert previous - 1 <= t["cache_n"] <= previous, t
                results.append(dict(depth=depth, label=label, timings=t))
                print(depth, label, t["prompt_n"], flush=True)
                previous = depth
            measured = [r["timings"]["prompt_n"] for r in results if r["label"]]
            assert measured[0] == measured[1]
            (out / "runs.json").write_text(json.dumps(results, indent=2) + "\n")
        finally:
            proc.terminate()
            proc.wait(timeout=30)


if __name__ == "__main__":
    main()
