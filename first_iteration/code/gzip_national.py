"""Compress finished national pulls: data_raw/national/*.jsonl -> *.jsonl.gz (stored in git LFS; the plain files
are git-ignored). Readers use jsonl_io.py, which takes either form.

A file counts as finished when its month has a .done marker (Italy CIG and Poland board pulls, which write
them) or, for the other sources, when it has not changed for 30 minutes. Every .gz is decompressed and compared byte for byte
with its source before it is kept. The plain files stay on disk unless you pass --delete, so a running step can
keep reading them.

Usage: python gzip_national.py [--delete]
"""
import gzip, hashlib, os, pathlib, shutil, sys, time

NAT = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "national"
# source prefix -> prefix of its .done marker (it_inst is written by the it_cig pull)
MARKER = {"it_cig": "it_cig", "it_inst": "it_cig", "pl_bzp": "pl_bzp", "pl_inst": "pl_inst"}
QUIET_S = 30 * 60


def sha(path, opener=open):
    h = hashlib.sha256()
    with opener(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def finished(f):
    prefix, tag = f.stem.rsplit("_", 1)
    if prefix in MARKER:
        return (NAT / f"{MARKER[prefix]}_{tag}.done").exists()
    return time.time() - f.stat().st_mtime > QUIET_S


def main(delete=False):
    done = skipped = 0
    for f in sorted(NAT.glob("*.jsonl")):
        gz = f.with_suffix(".jsonl.gz")
        if gz.exists() and gz.stat().st_mtime >= f.stat().st_mtime:
            ok = True  # already compressed and the plain file has not changed since
        elif not finished(f):
            print("skip, still being written:", f.name)
            skipped += 1
            continue
        else:
            tmp = gz.with_suffix(".gz.tmp")
            with open(f, "rb") as src, gzip.open(tmp, "wb", compresslevel=9) as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            ok = sha(tmp, gzip.open) == sha(f)
            if not ok:
                tmp.unlink()
                print("MISMATCH, not kept:", f.name)
                continue
            os.replace(tmp, gz)
            done += 1
        if delete and ok:
            f.unlink()
    print(f"compressed {done}, skipped {skipped}")


if __name__ == "__main__":
    main(delete="--delete" in sys.argv)
