"""Generate a synthetic example image: a textured wall with a red ball to remove."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

W, H = 1200, 800
rng = np.random.default_rng(7)

y, x = np.mgrid[0:H, 0:W]
wall = np.stack([150 + 40 * x / W, 170 + 30 * y / H, 190 - 30 * x / W], axis=-1)
wall += rng.normal(0, 6, (H, W, 1))  # plaster grain
img = np.clip(wall, 0, 255).astype(np.uint8)

for yy in range(0, H, 80):  # brick rows
    cv2.line(img, (0, yy), (W, yy), (120, 130, 145), 2)
    offset = 0 if (yy // 80) % 2 == 0 else 60
    for xx in range(offset, W, 120):
        cv2.line(img, (xx, yy), (xx, yy + 80), (120, 130, 145), 2)

cv2.circle(img, (640, 430), 110, (215, 40, 40), thickness=-1)  # the object to remove
cv2.circle(img, (605, 395), 28, (245, 140, 140), thickness=-1)  # highlight

out = Path(__file__).resolve().parents[1] / "examples" / "input.png"
out.parent.mkdir(exist_ok=True)
Image.fromarray(img).save(out)
print(out)
