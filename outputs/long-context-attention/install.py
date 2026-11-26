"""Install the measured gfx1100 backend and fast-128 launcher in a new directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def verify(path, expected):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    out = args.destination.resolve()
    ids = json.loads((here / "package.json").read_text())
    base = here.parent / "rdna3-context-tuned-v2.tar.zst"
    verify(base, ids["base_archive"])
    verify(here / "hip.zstpatch", ids["delta"])
    verify(here / "fast-128", ids["launcher"])
    verify(here / "attention.patch", ids["source"])
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Choose a new installation directory: {out}")
    with TemporaryDirectory(prefix=".rdna-install-", dir=out.parent) as temporary:
        tmp = Path(temporary)
        subprocess.run(["tar", "--zstd", "-xf", base, "-C", tmp, "--strip-components=1",
                        "rdna3-context-tuned-v2/runtime", "rdna3-context-tuned-v2/LLAMA-LICENSE"], check=True)
        hip = tmp / "runtime/libggml-hip.so.1.0.0"
        verify(hip, ids["base_backend"])
        rebuilt = tmp / "backend.tmp"
        subprocess.run(["zstd", "-q", "-d", "--patch-from=" + str(hip), here / "hip.zstpatch",
                        "-o", rebuilt], check=True)
        verify(rebuilt, ids["backend"])
        rebuilt.chmod(hip.stat().st_mode & 0o777)
        rebuilt.replace(hip)
        shutil.copy2(here / "fast-128", tmp)
        shutil.copy2(here / "attention.patch", tmp)
        out.mkdir()
        try:
            for file in tmp.iterdir():
                file.rename(out / file.name)
        except BaseException:
            shutil.rmtree(out)
            raise
    print(out / "fast-128")


if __name__ == "__main__":
    main()
