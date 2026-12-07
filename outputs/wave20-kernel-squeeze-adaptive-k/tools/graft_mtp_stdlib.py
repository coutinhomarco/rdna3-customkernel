#!/usr/bin/env python3
"""Zero-dependency stdlib equivalent of Unsloth's graft_mtp.py (exact same pre/post SHA-256 checks)."""
import hashlib, json, os, shutil, struct, sys, tempfile, urllib.request

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
OLD = "85a51187d937d87d799be9a10fa30732ee31432c"
CH = 64 << 20
FIX = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def header(b):
    def skip(p, t):
        if t in FIX: return p + FIX[t]
        if t == 8: return p + 8 + struct.unpack_from("<Q", b, p)[0]
        et, n = struct.unpack_from("<IQ", b, p); p += 12
        if et in FIX: return p + n * FIX[et]
        for _ in range(n): p = skip(p, et)
        return p
    _, nt, nkv = struct.unpack_from("<IQQ", b, 4); p, align, offs = 24, 32, []
    for _ in range(nkv):
        kl = struct.unpack_from("<Q", b, p)[0]; key = b[p + 8:p + 8 + kl]; t = struct.unpack_from("<I", b, p + 8 + kl)[0]; p += 12 + kl
        if key == b"general.alignment": align = struct.unpack_from("<I", b, p)[0]
        p = skip(p, t)
    for _ in range(nt):
        nl = struct.unpack_from("<Q", b, p)[0]; name = b[p + 8:p + 8 + nl]; p += 8 + nl
        nd = struct.unpack_from("<I", b, p)[0]; p += 8 + 8 * nd
        offs.append((struct.unpack_from("<Q", b, p)[0], name.startswith(b"blk.40."))); p += 8
    offs.sort(); mtp = [i for i, (_, m) in enumerate(offs) if m]; data = p + (-p) % align
    return p, data + offs[mtp[0]][0], (data + offs[mtp[-1] + 1][0] if mtp[-1] + 1 < len(offs) else None)


def hf_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "graft-mtp-stdlib/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_range(rp, a, b, out):
    url = f"https://huggingface.co/{REPO}/resolve/main/{rp}"
    req = urllib.request.Request(url, headers={"User-Agent": "graft-mtp-stdlib/1.0", "Range": f"bytes={a}-{b - 1}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        while True:
            buf = r.read(1 << 20)
            if not buf:
                break
            out.write(buf)


def find_repo_file_sha(basename, rev):
    # Query recursive tree at revision
    tree = hf_json(f"https://huggingface.co/api/models/{REPO}/tree/{rev}?recursive=1")
    for item in tree:
        if item.get("type") == "file" and os.path.basename(item["path"]) == basename:
            return item["path"], item["lfs"]["oid"]
    raise RuntimeError(f"{basename} not found in {REPO}@{rev}")


for f in sys.argv[1:]:
    f = os.path.realpath(f)
    bn = os.path.basename(f)
    size = os.path.getsize(f)
    rp, old_sha = find_repo_file_sha(bn, OLD)
    rp2, new_sha = find_repo_file_sha(bn, "main")
    assert rp == rp2
    print(f"Found {rp}: old={old_sha[:16]}... new={new_sha[:16]}...", flush=True)
    if old_sha == new_sha:
        print(f"{rp}: no MTP update published for this file yet")
        continue
    head = open(f, "rb").read(CH)
    hend, lo, hi = header(head)
    hi = hi or size
    print(f"Header end={hend}, MTP byte range=[{lo}, {hi}) ({(hi - lo)/1e6:.2f} MB)", flush=True)
    with tempfile.TemporaryFile(dir=os.path.dirname(f)) as t:
        fetch_range(rp, 0, hend, t)
        t.seek(0)
        if t.read() != head[:hend]:
            sys.exit(f"{rp}: header differs from Hugging Face, re-download this file")
        print("Header byte-identical to HF! Downloading updated MTP bytes...", flush=True)
        t.seek(0); t.truncate()
        fetch_range(rp, lo, hi, t)
        t.seek(0)
        ho, hn, hm = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
        with open(f, "rb") as fh:
            for a, b, mtp in ((0, lo, 0), (lo, hi, 1), (hi, size, 0)):
                while a < b:
                    c = fh.read(min(CH, b - a))
                    ho.update(c)
                    d = t.read(len(c)) if mtp else c
                    hn.update(d)
                    a += len(c)
                    if mtp:
                        hm.update(d)
        if ho.hexdigest() == new_sha:
            print(f"{rp}: already up to date!")
            continue
        if ho.hexdigest() != old_sha or hn.hexdigest() != new_sha:
            sys.exit(f"{rp}: sha256 check failed (got old={ho.hexdigest()[:16]}, new={hn.hexdigest()[:16]}), file NOT modified")
        print("Full pre/post SHA-256 verified 100%! Writing MTP bytes in-place...", flush=True)
        t.seek(0)
        with open(f, "r+b") as fh:
            fh.seek(lo)
            shutil.copyfileobj(t, fh, CH)
            fh.flush()
            os.fsync(fh.fileno())
    with open(f, "rb") as fh:
        fh.seek(lo)
        h = hashlib.sha256()
        while fh.tell() < hi:
            h.update(fh.read(min(CH, hi - fh.tell())))
    assert h.digest() == hm.digest(), f"{rp}: read-back check failed"
    print(f"SUCCESS! {rp}: MTP updated ({(hi - lo) / 1e6:.2f} MB written), sha256={new_sha}", flush=True)
