"""Pool the two 64K sessions at each memory clock and retain individual rates."""
import gzip
import json
from pathlib import Path

root = Path(__file__).resolve().parent
sessions = ("tuned-253-64", "memory-1300-64", "memory-1300-repeat-64", "memory-1275-repeat-64")
groups = {}
for name in sessions:
    path = root / name
    info = json.loads((path / "summary.json").read_text())
    run = json.loads(gzip.decompress((path / "64-direct.json.gz").read_bytes()))
    assert info["copies_exact"] and info["answers_and_scores_identical"]
    config = info["profile"]
    assert config["cap_w"] == 253 and config["offset_mv"] == -50
    groups.setdefault(config["max_mem_mhz"], []).append((name, info, run))

result = {"order": sessions, "clocks": {}}
for clock, pairs in groups.items():
    assert len(pairs) == 2
    metrics = result["clocks"][clock] = {}
    for kind in ("fresh", "coding", "copy"):
        counts = []
        times = []
        energies = []
        delivered = []
        for name, info, run in pairs:
            if kind == "fresh":
                counts.append(run["prefix"]["prompt_n"])
                times.append(run["prefix"]["prompt_ms"])
                delivered.append(counts[-1])
            else:
                rows = [row for row in run["tasks"] if row["kind"] == "code"] if kind == "coding" else run["copy"]["runs"]
                counts.append(sum(row["timings"]["predicted_n"] - 1 for row in rows))
                times.append(sum(row["timings"]["predicted_ms"] for row in rows))
                delivered.append(sum(row["timings"]["predicted_n"] for row in rows))
            energies.append(info["power"][kind]["sensor_joules"])
        metrics[kind] = {"per_session_tok_s": [1000 * n / ms for n, ms in zip(counts, times)],
                         "pooled_tok_s": 1000 * sum(counts) / sum(times),
                         "request_tokens_per_joule": sum(delivered) / sum(energies)}
result["percent_change"] = {k: 100*(result["clocks"][1300][k]["pooled_tok_s"] / result["clocks"][1275][k]["pooled_tok_s"]-1)
                            for k in ("fresh", "coding", "copy")}
(root / "memory-comparison.json").write_text(json.dumps(result, indent=2) + "\n")
