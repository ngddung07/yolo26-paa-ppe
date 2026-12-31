"""Draw labels on random converted images so you can check them by eye. Supplied code, written by Claude.

python3 runs/draw_boxes.py --count 50
python3 runs/draw_boxes.py --count 5 --blur-heads      for anything you show to others; check every face yourself
"""
import argparse
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from plumbing.labels import HEAD, NAMES, load_labels               # noqa: E402


def draw(image, g, blur):
    scale = image.width / g["size"][0]
    if blur:
        for b in g["boxes"][g["classes"] == HEAD] * scale:
            box = tuple(int(x) for x in b)
            image.paste(image.crop(box).filter(ImageFilter.GaussianBlur(25)), box)
    pen = ImageDraw.Draw(image)
    for b, c in zip(g["boxes"] * scale, g["classes"]):
        pen.rectangle(tuple(b), outline=f"hsl({c * 20}, 100%, 50%)", width=2)
        pen.text((b[0] + 3, b[1] + 2), NAMES[c], fill="white", stroke_width=1, stroke_fill="black")
    return image


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--blur-heads", action="store_true")
    a = p.parse_args()
    labels, out = load_labels(), ROOT / "outputs" / "drawn"
    out.mkdir(parents=True, exist_ok=True)
    for f in random.Random(a.seed).sample(sorted(labels), a.count):
        name = f"{Path(f).stem}.jpg"
        with Image.open(ROOT / "outputs" / "data" / "images" / name) as im:
            draw(im.convert("RGB"), labels[f], a.blur_heads).save(out / name)
    print(f"wrote {a.count} images to {out}")
