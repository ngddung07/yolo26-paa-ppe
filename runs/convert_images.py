"""Turn images.zip into 1280-pixel JPEGs plus YOLO label files, without unpacking it. Written by Claude.

python3 runs/convert_images.py /path/to/images.zip
"""
import os
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from plumbing.labels import load_labels, to_yolo                    # noqa: E402

WIDTH = 1280
_zip = None


def start(path):
    global _zip
    _zip = zipfile.ZipFile(path)


def convert(job):
    from PIL import Image
    member, target, size = job
    if target.exists():
        return
    with _zip.open(member) as f, Image.open(f) as im:
        if im.size != size:
            raise ValueError(f"{member} is {im.size}, but its labels say {size}")
        small = im.convert("RGB").resize((WIDTH, round(size[1] * WIDTH / size[0])), Image.Resampling.LANCZOS)
    part = target.with_suffix(".part")          # so a stopped run never leaves half an image behind
    small.save(part, "JPEG", quality=90)
    part.rename(target)


def main(path, out=ROOT / "outputs" / "data", labels=None):
    labels = labels or load_labels()
    members = {Path(n).name: n for n in zipfile.ZipFile(path).namelist() if n.endswith(".png")}
    missing = sorted(set(labels) - set(members))
    if missing:
        raise SystemExit(f"{len(missing)} labelled images are not in the zip, for example {missing[0]}")
    for d in ("images", "labels"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for frame, g in labels.items():
        rows = zip(g["classes"], to_yolo(g["boxes"], *g["size"]))
        (out / "labels" / f"{Path(frame).stem}.txt").write_text(
            "".join(f"{c} {' '.join(f'{x:.6f}' for x in b)}\n" for c, b in rows))
    jobs = [(members[f], out / "images" / f"{Path(f).stem}.jpg", g["size"]) for f, g in labels.items()]
    with Pool(min(6, os.cpu_count()), start, (path,)) as pool:
        for i, _ in enumerate(pool.imap_unordered(convert, jobs, chunksize=8), 1):
            if i % 200 == 0 or i == len(jobs):
                print(f"\r{i}/{len(jobs)}", end="", file=sys.stderr)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
