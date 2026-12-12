"""Safe archive verification + extraction into <PROJECT_ROOT>/datasets/raw.

  python scripts/extract_archives.py toronto  <zip>            # CRC-test all members, extract all
  python scripts/extract_archives.py paris    <zip> [--partial] # extract coarse-class train/test + docs
  python scripts/extract_archives.py testzip  <zip>            # full CRC test only (no extraction)

Safety: rejects absolute paths, '..' components, symlinks and anything resolving outside the
destination. zipfile verifies each member's CRC-32 while extracting (BadZipFile on mismatch).
--partial: the archive is a sparse re-assembly (only some 128 MiB chunks present); only the
requested members are read and each is CRC-verified, so a missing region cannot go unnoticed.
"""
import json
import os
import stat
import sys
import time
import zipfile
import zlib
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
LOG = ROOT / "research_logs/dataset_transfer.log"
INTEGRITY = ROOT / "research_logs/dataset_integrity.json"
PARIS_KEEP = ("Benchmark/readme.txt", "Benchmark/training_10_classes/", "Benchmark/test_10_classes/")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] [remote] {msg}"
    print(line)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def update_integrity(key, value):
    d = json.load(open(INTEGRITY)) if INTEGRITY.exists() else {}
    d.setdefault(key, {}).update(value)
    tmp = INTEGRITY.with_suffix(".tmp")
    json.dump(d, open(tmp, "w"), indent=2)
    os.replace(tmp, INTEGRITY)


def safe_members(z, dest, select=None):
    dest = dest.resolve()
    out = []
    for i in z.infolist():
        n = i.filename
        if select and not any(n == s or n.startswith(s) for s in select):
            continue
        if n.startswith("/") or ".." in Path(n).parts or "\\" in n:
            raise ValueError(f"unsafe path in archive: {n}")
        if stat.S_ISLNK(i.external_attr >> 16):
            raise ValueError(f"symlink in archive: {n}")
        if not str((dest / n).resolve()).startswith(str(dest)):
            raise ValueError(f"path escapes destination: {n}")
        out.append(i)
    return out


def crc_file(path):
    c = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                return c & 0xFFFFFFFF
            c = zlib.crc32(b, c)


def extract(zip_path, dest, select=None, key=""):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        members = safe_members(z, dest, select)
        log(f"{key}: {len(members)} members selected for extraction to {dest}")
        done = {}
        for i in members:
            target = dest / i.filename
            if i.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists() and target.stat().st_size == i.file_size and crc_file(target) == i.CRC:
                done[i.filename] = {"size": i.file_size, "crc32": f"{i.CRC:08x}", "status": "already extracted, CRC ok"}
                continue
            z.extract(i, dest)  # raises BadZipFile on CRC mismatch
            ok = crc_file(target) == i.CRC
            if not ok:
                raise zipfile.BadZipFile(f"CRC mismatch after extraction: {i.filename}")
            done[i.filename] = {"size": i.file_size, "crc32": f"{i.CRC:08x}", "status": "extracted, CRC ok"}
            log(f"{key}: extracted {i.filename} ({i.file_size} bytes, CRC {i.CRC:08x} ok)")
    update_integrity(key, {"extracted_members": done, "extracted_to": str(dest), "extraction_time": time.ctime()})
    return done


def testzip(zip_path, key):
    t = time.time()
    with zipfile.ZipFile(zip_path) as z:
        bad = z.testzip()
        n = len(z.infolist())
    res = {"crc_test": "PASS" if bad is None else f"FAIL ({bad})", "members": n,
           "crc_test_seconds": round(time.time() - t, 1)}
    update_integrity(key, res)
    log(f"{key}: zip CRC test of all {n} members: {res['crc_test']}")
    return bad is None


if __name__ == "__main__":
    mode, zp = sys.argv[1], Path(sys.argv[2])
    if mode == "toronto":
        if not testzip(zp, "Toronto_3D.zip"):
            sys.exit(2)
        extract(zp, ROOT / "datasets/raw/Toronto_3D", None, "Toronto_3D.zip")
    elif mode == "paris":
        if "--partial" not in sys.argv and not testzip(zp, "Benchmark.zip"):
            sys.exit(2)
        extract(zp, ROOT / "datasets/raw/Paris-Lille-3D", PARIS_KEEP, "Benchmark.zip")
    elif mode == "testzip":
        sys.exit(0 if testzip(zp, zp.name) else 2)
