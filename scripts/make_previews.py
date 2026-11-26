"""Run both demo graphs and build the side-by-side previews used in the README."""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load(path, size):
    img = Image.open(path)
    img = np.array(img.convert("RGB"))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def row(paths, out, height=300):
    tiles = []
    for p in paths:
        w, h = Image.open(p).size
        tiles.append(load(p, (round(w * height / h), height)))
    gap = np.full((height, 8, 3), 255, np.uint8)
    strip = tiles[0]
    for tile in tiles[1:]:
        strip = np.hstack([strip, gap, tile])
    Image.fromarray(strip).save(out)
    print(out)


for graph in ["inpaint_demo.json", "img2img_demo.json"]:
    subprocess.run([sys.executable, "-m", "pygen", "run", f"graphs/{graph}", "--log-dir", "out/runs"], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)

row([ROOT / "examples/input.png", ROOT / "out/inpaint_2.png", ROOT / "out/inpaint_1.png"], ROOT / "examples/preview_inpaint.png")
row([ROOT / "examples/input.png", ROOT / "out/img2img_1.png", ROOT / "out/img2img_2.png"], ROOT / "examples/preview_img2img.png")
