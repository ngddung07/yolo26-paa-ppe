"""Download images.zip (34.5 GB) from Zenodo and verify its MD5. Supplied code, written by Claude.

python3 runs/fetch_images.py --to FOLDER --yes          run again to resume a stopped download

The file comes in chunks over a few connections, because one connection to Zenodo is slow. Each chunk is
saved on its own and resumes where it stopped. At the end the chunks are joined in order, each one deleted
once it is joined, so the disk never holds much more than one copy of the file.
"""
import argparse
import hashlib
import http.client
import shutil
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://zenodo.org/records/13851664/files/images.zip"
SIZE, MD5 = 34_458_248_877, "acadd2b10f9457bc0337b7c81ebd3181"
SPARE = 15_000_000_000      # keep free after the download, for the JPEGs, packages and models
CHUNK = 500_000_000


def get_chunk(url, path, start, end, done, lock):
    """Fetch bytes start..end-1 into path, resuming from what it already holds."""
    for attempt in range(30):
        have = path.stat().st_size if path.exists() else 0
        if have == end - start:
            return
        if have > end - start:
            path.unlink()
            continue
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{end - 1}"})
            with urllib.request.urlopen(request, timeout=60) as r, open(path, "ab") as f:
                if r.status != 206:
                    raise OSError(f"expected a partial response, got {r.status}")
                while block := r.read(1 << 20):
                    f.write(block)
                    with lock:
                        done[0] += len(block)
        except (OSError, http.client.HTTPException) as e:   # includes a connection cut mid-chunk
            print(f"\n{path.name}: {e}; retrying", file=sys.stderr)
            time.sleep(min(300, 5 * 2 ** min(attempt, 6)))
    raise SystemExit(f"{path.name} failed 30 times; run again later to resume")


def fetch(url, target, size, md5, connections=4, chunk=CHUNK):
    parts = target.with_name(target.name + ".parts")
    parts.mkdir(exist_ok=True)
    spans = [(parts / f"{i:04d}", s, min(s + chunk, size)) for i, s in enumerate(range(0, size, chunk))]
    joined = target.with_name(target.name + ".joining")
    if joined.exists():
        raise SystemExit(f"{joined} is left from a stopped join; delete it and the run starts the join again")
    done, lock = [sum(p.stat().st_size for p, _, _ in spans if p.exists())], threading.Lock()
    stop = threading.Event()

    def report():
        start, first = time.time(), done[0]
        while not stop.wait(30):
            rate = (done[0] - first) / (time.time() - start)
            left = (size - done[0]) / rate / 3600 if rate else float("inf")
            print(f"{done[0] / size:6.1%}  {rate / 1e6:.2f} MB/s  about {left:.1f} h left", flush=True)

    threading.Thread(target=report, daemon=True).start()
    with ThreadPoolExecutor(connections) as pool:
        for job in [pool.submit(get_chunk, url, p, s, e, done, lock) for p, s, e in spans]:
            job.result()
    stop.set()
    digest = hashlib.md5()
    with open(joined, "wb") as out:
        for p, _, _ in spans:
            with open(p, "rb") as f:
                while block := f.read(1 << 24):
                    digest.update(block)
                    out.write(block)
    if joined.stat().st_size != size or digest.hexdigest() != md5:
        raise SystemExit(f"{joined} failed its size or MD5 check; the chunks are kept, so check them before deleting")
    joined.rename(target)
    shutil.rmtree(parts)
    print(f"verified {target}: {size} bytes, MD5 {md5}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--to", type=Path, required=True, help="folder for images.zip")
    p.add_argument("--yes", action="store_true", help="confirm the 34.5 GB download")
    p.add_argument("--connections", type=int, default=4)
    a = p.parse_args()
    target = a.to / "images.zip"
    if target.exists():
        raise SystemExit(f"{target} already exists")
    # WSL reports its virtual disk's size, not the real free space on C:, so check both.
    free = min(shutil.disk_usage(d).free for d in (a.to, "/mnt/c") if Path(d).exists())
    parts = target.with_name(target.name + ".parts")
    have = sum(f.stat().st_size for f in parts.iterdir()) if parts.exists() else 0
    print(f"free: {free / 1e9:.1f} GB, still to download: {(SIZE - have) / 1e9:.1f} GB")
    if free < SIZE - have + SPARE:
        raise SystemExit("not enough free space")
    if not a.yes:
        raise SystemExit("nothing downloaded; add --yes to start")
    fetch(URL, target, SIZE, MD5, a.connections)
