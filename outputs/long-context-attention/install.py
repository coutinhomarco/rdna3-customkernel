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


def apply_delta(library, delta, ids, key="backend"):
    verify(library, ids["base_" + key])
    verify(delta, ids["delta"])
    rebuilt = library.with_suffix(".tmp")
    subprocess.run(["zstd", "-q", "-d", "--patch-from=" + str(library), delta, "-o", rebuilt], check=True)
    verify(rebuilt, ids[key])
    rebuilt.chmod(library.stat().st_mode & 0o777)
    rebuilt.replace(library)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--with-conv-concat", action="store_true",
                        help="Include the custom state-space convolution input kernel")
    parser.add_argument("--with-shared-slots", action="store_true",
                        help="Include the convolution kernel and share speculative rollback indices across layers")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    out = args.destination.resolve()
    ids = json.loads((here / "package.json").read_text())
    base = here.parent / "rdna3-context-tuned-v2.tar.zst"
    verify(base, ids["base_archive"])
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
        apply_delta(hip, here / "hip.zstpatch", ids)
        launcher = here / "fast-128"
        if args.with_conv_concat or args.with_shared_slots:
            extra = here.parent / "conv-concat"
            variant = json.loads((extra / "package.json").read_text())
            launcher = extra / "fast-128"
            verify(launcher, variant["launcher"])
            verify(extra / "concat.patch", variant["source"])
            apply_delta(hip, extra / "hip.zstpatch", variant)
            shutil.copy2(extra / "concat.patch", tmp)
        if args.with_shared_slots:
            extra = here.parent / "rollback-slots"
            variant = json.loads((extra / "package.json").read_text())
            verify(extra / "shared-slots.patch", variant["source"])
            apply_delta(tmp / "runtime/libllama.so.1.0.0", extra / "llama.zstpatch", variant, "library")
            shutil.copy2(extra / "shared-slots.patch", tmp)
            shutil.copy2(launcher, tmp / "fast-128-combined")
            launcher = extra / "fast-128"
            verify(launcher, variant["launcher"])
        shutil.copy2(launcher, tmp)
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
