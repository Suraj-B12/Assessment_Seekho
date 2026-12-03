"""Server-side "red pen" marks with PIL. The SVG overlay in web/ is the primary renderer;
this exists for README screenshots and clients without JS.

lines: [{"n", "box_2d": [ymin, xmin, ymax, xmax] (0-1000), "status": correct|error|root_cause|ecf|unverified|ignored}]
"""
from __future__ import annotations

import io
import math
import random

from PIL import Image, ImageDraw, ImageOps

RED = (214, 40, 57)
GREEN = (22, 150, 90)
AMBER = (226, 150, 20)
GREY = (120, 120, 130)


def _px(box: list[int], w: int, h: int) -> tuple[float, float, float, float]:
    y0, x0, y1, x1 = box
    return x0 * w / 1000, y0 * h / 1000, x1 * w / 1000, y1 * h / 1000


def _wobbly_ellipse(d: ImageDraw.ImageDraw, x0, y0, x1, y1, width: int, seed: int) -> None:
    rnd = random.Random(seed)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx, ry = (x1 - x0) / 2 + 18, (y1 - y0) / 2 + 12
    pts = []
    for i in range(0, 380, 6):  # a little over 360 degrees, like a real pen stroke
        t = math.radians(i - 15)
        j = 1 + rnd.uniform(-0.03, 0.03)
        pts.append((cx + rx * j * math.cos(t), cy + ry * j * math.sin(t) - 0.04 * ry * (i / 360)))
    d.line(pts, fill=RED, width=width, joint="curve")


def _tick(d, x, y, s, width):
    d.line([(x, y), (x + s * 0.35, y + s * 0.4), (x + s, y - s * 0.55)], fill=GREEN, width=width, joint="curve")


def draw_marks(image_bytes: bytes, lines: list[dict]) -> bytes:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    w, h = img.size
    d = ImageDraw.Draw(img)
    pen = max(3, w // 220)
    for ln in lines:
        box = ln.get("box_2d") or []
        if len(box) != 4:
            continue
        x0, y0, x1, y1 = _px(box, w, h)
        st = ln.get("status")
        s = max(18, (y1 - y0) * 0.6)
        if st in ("error", "root_cause"):
            _wobbly_ellipse(d, x0, y0, x1, y1, pen, seed=int(ln.get("n", 0)))
        elif st in ("correct", "fixed"):
            _tick(d, min(x1 + 20, w - s - 4), (y0 + y1) / 2, s, pen)
        elif st == "ecf":
            r = s / 2
            cx, cy = min(x1 + 20 + r, w - r - 4), (y0 + y1) / 2
            d.arc([cx - r, cy - r, cx + r, cy + r], 40, 330, fill=AMBER, width=pen)
        elif st == "unverified":
            d.text((min(x1 + 20, w - 30), y0), "?", fill=GREY)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
