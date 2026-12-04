#!/usr/bin/env python3
"""Inspect physical RAM residency (mincore) and /proc stats for a running llama-server PID."""
import ctypes
import mmap
import os
import sys

libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
libc.mincore.restype = ctypes.c_int
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
libc.mmap.restype = ctypes.c_void_p
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.munmap.restype = ctypes.c_int

SHARD2 = "/home/marco/llama-benchmarks/models/Qwen4-35B-A3B-UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf"

def check_mincore(path):
    size = os.path.getsize(path)
    pg = os.sysconf("SC_PAGE_SIZE")
    n_pages = (size + pg - 1) // pg
    res_pages = 0
    chunk_pages = 1024 * 64  # 256 MiB chunks
    with open(path, "rb") as f:
        base = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, f.fileno(), 0)
        if base in (None, -1, 0xffffffffffffffff):
            raise OSError(ctypes.get_errno(), "mmap failed")
        try:
            vec = (ctypes.c_ubyte * chunk_pages)()
            off_pages = 0
            while off_pages < n_pages:
                cnt = min(chunk_pages, n_pages - off_pages)
                ret = libc.mincore(ctypes.c_void_p(base + off_pages * pg), cnt * pg, vec)
                if ret != 0:
                    raise OSError(ctypes.get_errno(), "mincore failed")
                res_pages += sum(1 for i in range(cnt) if (vec[i] & 1))
                off_pages += cnt
        finally:
            libc.munmap(ctypes.c_void_p(base), size)
    return res_pages, n_pages, (res_pages * pg) / 1048576.0, (size / 1048576.0)

def read_proc(pid):
    out = {}
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            for k in ("VmPeak", "VmRSS", "VmHWM", "VmSwap", "VmLck", "RssAnon", "RssFile"):
                if line.startswith(k + ":"):
                    out[k] = line.split(":", 1)[1].strip()
    with open(f"/proc/{pid}/stat") as f:
        parts = f.read().split()
        out["minflt"] = int(parts[9])
        out["majflt"] = int(parts[11])
    with open(f"/proc/{pid}/io") as f:
        for line in f:
            k, v = line.strip().split(": ", 1)
            out[f"io_{k}"] = int(v)
    return out

if __name__ == "__main__":
    if len(sys.argv) > 1:
        pid = int(sys.argv[1])
        p = read_proc(pid)
        print("PROC:", p)
    rp, npg, r_mib, t_mib = check_mincore(SHARD2)
    print(f"MINCORE_SHARD2: {rp}/{npg} pages ({100.0*rp/npg:.2f}%), {r_mib:.1f}/{t_mib:.1f} MiB resident in page cache")
