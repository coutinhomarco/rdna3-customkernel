#!/usr/bin/env python3
"""Score JSON exactly and execute generated functions with hidden tests in a local sandbox."""

import argparse
import json
from pathlib import Path
import re
import resource
import subprocess
import tempfile
from fixture import tasks


def unfence(text):
    m = re.fullmatch(r"\s*```(?:python|json)?\s*\n(.*?)\n?```\s*", text, re.S | re.I)
    return m[1].strip() if m else text.strip()


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (3, 4))
    resource.setrlimit(resource.RLIMIT_AS, (350 * 2**20, 350 * 2**20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))


def check_code(task, text):
    driver = """import contextlib,io,json,runpy,sys
spec=json.load(sys.stdin)
with contextlib.redirect_stdout(io.StringIO()):
    fn=runpy.run_path('/case/solution.py')[spec['fn']]
    passed=[]
    for args,want in spec['cases']:
        try:
            got=fn(*args)
            passed.append(type(got) is type(want) and got==want)
        except Exception:
            passed.append(False)
print(json.dumps(passed))"""
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "solution.py").write_text(unfence(text))
        cmd = [
            "bwrap",
            "--unshare-all",
            "--new-session",
            "--die-with-parent",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib",
            "/lib64",
            "--tmpfs",
            "/tmp",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--ro-bind",
            tmp,
            "/case",
            "--chdir",
            "/case",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin",
            "/usr/bin/python",
            "-I",
            "-S",
            "-B",
            "-c",
            driver,
        ]
        try:
            res = subprocess.run(
                cmd,
                input=json.dumps({"fn": task["fn"], "cases": task["cases"]}),
                text=True,
                capture_output=True,
                timeout=6,
                preexec_fn=limits,
            )
            passed = (
                json.loads(res.stdout)
                if res.returncode == 0
                else [False] * len(task["cases"])
            )
            assert len(passed) == len(task["cases"])
            return dict(
                passed=all(passed),
                passed_cases=sum(passed),
                total_cases=len(passed),
                failures=[task["cases"][i] for i, ok in enumerate(passed) if not ok][
                    :5
                ],
                error=res.stderr[-650:],
            )
        except (ValueError, subprocess.TimeoutExpired, AssertionError) as e:
            return dict(
                passed=False,
                passed_cases=0,
                total_cases=len(task["cases"]),
                error=str(e),
            )


def grade(row, task):
    text = row["answer"]
    if task["kind"] == "json":
        try:
            got = json.loads(unfence(text))
            want = task["expected"]
            return dict(
                passed=json.dumps(got, sort_keys=True)
                == json.dumps(want, sort_keys=True),
                expected=want,
                actual=got,
            )
        except ValueError:
            return dict(passed=False, expected=task["expected"], actual=text)
    if task["kind"] == "code":
        return check_code(task, text)
    # Show the original prose for human review alongside the mechanical evidence checks.
    low = text.lower()
    checks = dict(
        worker="settler" in low,
        duplicate=("duplicat" in low or "twice" in low or "double" in low),
        identifier=(
            "request_tag" in low or "request tag" in low or "request-tag" in low
        ),
        cause=any(
            w in low
            for w in [
                "lost",
                "loss",
                "missing",
                "dropped",
                "strip",
                "omitt",
                "lack",
                "skip",
                "bypass",
                "lost",
                "failed",
                "without",
                "n't",
                "absent",
                "ignored",
                "unchecked",
                "did not",
                "was not",
                "were not",
            ]
        ),
        permanent_check=(
            any(
                w in low
                for w in [
                    "check",
                    "verif",
                    "validat",
                    "compar",
                    "enforc",
                    "lookup",
                    "look up",
                    "deduplic",
                ]
            )
            and any(w in low for w in ["persist", "durab", "stored"])
            and ("retr" in low or "replay" in low)
        ),
        unknown_impact=(
            ("impact" in low or "dollar" in low or "financial" in low or "loss" in low)
            and any(
                w in low
                for w in [
                    "unknown",
                    "not ",
                    "no ",
                    "undetermined",
                    "unquantif",
                    "never",
                    "undocumented",
                    "unreported",
                    "n't",
                    "unavailable",
                    "unestablish",
                    "unspecified",
                ]
            )
        ),
        word_limit=len(text.split()) <= 75,
    )
    return dict(passed=all(checks.values()), criteria=checks, words=len(text.split()))


def score(path):
    data = json.loads(path.read_text())
    suite = tasks()
    if data.get("code_only"):
        suite = [t for t in suite if t["kind"] == "code"]
        if data.get("reasoning_checks"):
            suite += [
                t
                for t in tasks()
                if t["name"] in ("cross-file invoices", "midnight handoffs")
            ]
    assert [r["name"] for r in data["tasks"]] == [r["name"] for r in suite]
    return {t["name"]: grade(row, t) for row, t in zip(data["tasks"], suite)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.result), indent=2))
