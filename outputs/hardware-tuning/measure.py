"""Benchmark one manually selected RX 7900 XT profile and read AMDGPU telemetry."""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time

def number(path):
    return int(path.read_text())

def profile(device, hwmon):
    od = (device / "pp_od_clk_voltage").read_text()
    def get(pattern):
        return int(re.search(pattern, od, flags=re.IGNORECASE | re.MULTILINE)[1])
    return {"cap_w": number(hwmon / "power1_cap") / 1e6,
            "factory_w": number(hwmon / "power1_cap_default") / 1e6,
            "max_mem_mhz": get(r"OD_MCLK:\s*0:[^\n]+\n1:\s*(\d+)"),
            "offset_mv": get(r"OD_VDDGFX_OFFSET:\s*(-?\d+)"),
            "sclk_limits_mhz": [get(r"OD_SCLK:\s*0:\s*(\d+)"), get(r"OD_SCLK:\s*0:[^\n]+\n1:\s*(\d+)")],
            "performance_level": (device / "power_dpm_force_performance_level").read_text().strip()}

def sample(device, hw):
    return dict(time=time.monotonic(), watts=number(hw / "power1_average") / 1e6,
                busy_percent=number(device / "gpu_busy_percent"),
                gfx_mhz=number(hw / "freq1_input") / 1e6,
                mem_mhz=number(hw / "freq2_input") / 1e6,
                voltage_mv=number(hw / "in0_input"),
                edge_c=number(hw / "temp1_input") / 1000,
                junction_c=number(hw / "temp2_input") / 1000,
                memory_c=number(hw / "temp3_input") / 1000)

def request_power(samples, requests):
    results = {}
    for label, selected in (("fresh", requests[:1]), ("copy", requests[1:4]), ("coding", requests[4:8])):
        seconds = joules = 0.
        kept = []
        for request in selected:
            start, stop = request["start"], request["end"]
            for a, b in zip(samples, samples[1:]):
                lo, hi = max(start, a["time"]), min(stop, b["time"])
                if lo >= hi:
                    continue
                interval = b["time"] - a["time"]
                delta = b["watts"] - a["watts"]
                mean_w = a["watts"] + delta * ((hi + lo) / 2 - a["time"]) / interval
                seconds += hi - lo
                joules += (hi - lo) * mean_w
            kept.extend(s for s in samples if start <= s["time"] <= stop)
        duration = sum(r["end"] - r["start"] for r in selected)
        if not kept or abs(duration - seconds) > .05:
            raise RuntimeError(f"Incomplete power sampling for {label}")
        tokens = sum(r["timings"]["prompt_n" if label == "fresh" else "predicted_n"] for r in selected)
        results[label] = dict(mean_w=joules/seconds, sensor_joules=joules,
                              tokens_per_joule=tokens/joules, request_seconds=seconds,
                              max_junction_c=max(s["junction_c"] for s in kept),
                              max_memory_c=max(s["memory_c"] for s in kept),
                              median_gfx_mhz=statistics.median(s["gfx_mhz"] for s in kept),
                              median_mem_mhz=statistics.median(s["mem_mhz"] for s in kept))
    return results

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "gpu_lock", "launcher", "device"):
        parser.add_argument("--" + flag.replace("_","-"), type=Path, required=True)
    parser.add_argument("--window", choices=(64,128), type=int, default=64)
    parser.add_argument("--cap", type=float, required=True)
    parser.add_argument("--mem", type=int, required=True)
    parser.add_argument("--offset", type=int, required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    device = args.device.resolve()
    hw, = (device / "hwmon").glob("hwmon*")
    repo = Path(__file__).resolve().parents[2]
    assert (device / "vendor").read_text().strip() == "0x1002" and (device / "device").read_text().strip() == "0x744c"
    assert [(hw / f"temp{i}_label").read_text().strip() for i in (1,2,3)] == ["edge","junction","mem"]
    assert [(hw / f"freq{i}_label").read_text().strip() for i in (1,2)] == ["sclk","mclk"]
    wanted = (args.cap, args.mem, args.offset)
    with args.gpu_lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        initial = profile(device, hw)
        if tuple(initial[k] for k in ("cap_w", "max_mem_mhz", "offset_mv")) != wanted:
            raise SystemExit(f"Expected {wanted}. Read {initial}")
        output.mkdir(parents=True, exist_ok=False)
        (output / "profile.json").write_text(json.dumps(initial, indent=2) + "\n")
        trace = output / "requests.jsonl"
        command = [sys.executable, "-B", repo / "outputs/context-tuned/benchmark.py",
                   "--launcher", args.launcher.resolve(), "--out", output, "--window", str(args.window),
                   "--phase", "direct", "--request-trace", trace]
        env = {k:v for k,v in os.environ.items() if not k.startswith("GGML_RDNA3_")}
        critical = {key:number(hw / f"temp{i}_crit") / 1000 for key,i in
                    (("edge_c",1),("junction_c",2),("memory_c",3))}
        samples = []
        proc = subprocess.Popen(command, env=env, start_new_session=True)
        try:
            with (output / "sensors.jsonl").open("w", buffering=1) as fp:
                while True:
                    current = sample(device, hw)
                    samples.append(current)
                    fp.write(json.dumps(current) + "\n")
                    if profile(device, hw) != initial:
                        raise RuntimeError("GPU settings changed during the measurement")
                    if any(current[k] >= v for k,v in critical.items()):
                        raise RuntimeError("GPU reached a driver-reported critical temperature")
                    if proc.poll() is not None:
                        break
                    time.sleep(.5)
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, command)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
    result = json.loads((output / f"{args.window}-direct.json").read_text())
    reference = next(x["run"] for x in json.loads(gzip.decompress(
        (repo / "outputs/context-tuned/qualification.json.gz").read_bytes())) if x["window"] == args.window and x["phase"] == "direct")
    def answers(run):
        return {task["name"]: (task["answer"], task["verdict"]) for task in run["tasks"]}
    same = answers(result) == answers(reference) and result["fresh_answer"] == reference["fresh_answer"]
    expected = reference["copy"]["runs"]
    copies = result["copy"]["runs"]
    copy_ok = len(copies) == 3 and all(r["exact_source_prefix"] and r["sha256"] == base["sha256"] for r,base in zip(copies,expected))
    req = [json.loads(s) for s in trace.read_text().splitlines()]
    assert [r["output_limit"] for r in req] == [8,512,512,512]+[1600]*13
    assert [r["timings"] for r in req[4:8]] == [t["timings"] for t in result["tasks"] if t["kind"]=="code"]
    assert result["prefix"]["cache_n"]==0 and result["prefix"]["prompt_n"]==reference["prefix"]["prompt_n"]
    def rate(rows):
        return 1000*sum(r["timings"]["predicted_n"]-1 for r in rows)/sum(r["timings"]["predicted_ms"] for r in rows)
    summary = dict(profile=initial, fresh_tok_s=result["prefix"]["prompt_per_second"],
                   coding_tok_s=rate([r for r in result["tasks"] if r["kind"]=="code"]),
                   copy_tok_s=rate(copies), power=request_power(samples,req), copies_exact=copy_ok,
                   answers_and_scores_identical=same, direct_sha256=hashlib.sha256((output/f"{args.window}-direct.json").read_bytes()).hexdigest())
    (output / "summary.json").write_text(json.dumps(summary,indent=2) + "\n")
    print(json.dumps(summary,indent=2))
    if not same or not copy_ok:
        raise RuntimeError("Output quality differed from reference")
if __name__ == "__main__":
    main()
