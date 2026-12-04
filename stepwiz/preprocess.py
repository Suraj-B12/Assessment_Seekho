"""Image preprocessing for StepWiz READ.

* `prepare(image_bytes)` applies the EXIF transpose (phone photos arrive rotated), converts to RGB and resizes
  to a VLM-friendly size. The *same* prepared image is what the UI displays, so normalised boxes map 1:1.
* `enhance(...)` produces optional variants (CLAHE contrast, shadow removal) for difficult photos.
* `crop_box(...)` crops a normalised [ymin, xmin, ymax, xmax] (0-1000) box with padding, upscaled for re-reading.
* `segment_lines(...)` is the deterministic fallback line finder (horizontal projection profile) for when the
  VLM's boxes are garbage.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass
class Prepared:
    image: Image.Image          # RGB, EXIF-corrected, resized
    jpeg: bytes                 # what we send to the model / show in the UI
    width: int
    height: int
    scale: float                # prepared / original (long edge)


def load(image_bytes: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def to_jpeg(img: Image.Image, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def prepare(image_bytes: bytes, long_edge: int = 1600, min_long_edge: int = 1000) -> Prepared:
    """EXIF-fix and resize so the long edge is `long_edge` (upscale small images to `min_long_edge`)."""
    img = load(image_bytes)
    w, h = img.size
    le = max(w, h)
    target = le
    if le > long_edge:
        target = long_edge
    elif le < min_long_edge:
        target = min_long_edge
    scale = target / le
    if scale != 1.0:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    return Prepared(img, to_jpeg(img), img.size[0], img.size[1], scale)


def enhance(img: Image.Image, mode: str = "clahe") -> Image.Image:
    """Contrast variants for faint pencil / shadowed photos. Keeps colour space RGB."""
    arr = np.array(img)
    if mode == "clahe":
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
    elif mode == "shadow":
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        bg = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 21)
        diff = 255 - cv2.absdiff(gray, bg)
        norm = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        out = cv2.cvtColor(norm, cv2.COLOR_GRAY2RGB)
    else:
        raise ValueError(mode)
    return Image.fromarray(out)


# ---------------------------------------------------------------- boxes

def clamp_box(box: list[float]) -> list[int] | None:
    """Validate a normalised [ymin, xmin, ymax, xmax] 0-1000 box; returns None if unusable."""
    if not box or len(box) != 4:
        return None
    try:
        y0, x0, y1, x1 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    y0, y1 = sorted((y0, y1))
    x0, x1 = sorted((x0, x1))
    y0, x0 = max(0.0, y0), max(0.0, x0)
    y1, x1 = min(1000.0, y1), min(1000.0, x1)
    if y1 - y0 < 4 or x1 - x0 < 8:          # degenerate
        return None
    if (y1 - y0) > 700 and (x1 - x0) > 900:  # whole-page box: useless for pointing at a line
        return None
    return [round(y0), round(x0), round(y1), round(x1)]


def normalise_box(box: list[float], fmt: str, width: int, height: int) -> list[int] | None:
    """Convert a model's box to StepWiz's [ymin, xmin, ymax, xmax] in 0-1000.

    fmt:
      "yxyx1000"  Gemini style: [ymin, xmin, ymax, xmax] 0-1000      (our schema)
      "xyxy1000"  Qwen3-VL style: [x1, y1, x2, y2] 0-1000
      "xyxy_px"   Qwen2.5-VL style: [x1, y1, x2, y2] absolute pixels of the image the model saw
    """
    if not box or len(box) != 4:
        return None
    a, b, c, d = (float(v) for v in box)
    if fmt == "yxyx1000":
        return clamp_box([a, b, c, d])
    if fmt == "xyxy1000":
        return clamp_box([b, a, d, c])
    if fmt == "xyxy_px":
        return clamp_box([b / height * 1000, a / width * 1000, d / height * 1000, c / width * 1000])
    raise ValueError(fmt)


def box_to_px(box: list[int], width: int, height: int) -> tuple[int, int, int, int]:
    y0, x0, y1, x1 = box
    return (round(x0 / 1000 * width), round(y0 / 1000 * height), round(x1 / 1000 * width), round(y1 / 1000 * height))


def crop_box(img: Image.Image, box: list[int], pad: float = 0.35, min_width: int = 1100,
             max_width: int = 1600) -> Image.Image:
    """Crop a normalised box with vertical padding (fraction of line height) and horizontal padding, then upscale."""
    W, H = img.size
    x0, y0, x1, y1 = box_to_px(box, W, H)
    lh = max(8, y1 - y0)
    py = int(lh * pad)
    px = int(max(12, 0.04 * W))
    x0, x1 = max(0, x0 - px), min(W, x1 + px)
    y0, y1 = max(0, y0 - py), min(H, y1 + py)
    crop = img.crop((x0, y0, x1, y1))
    cw = crop.size[0]
    if cw < min_width:
        s = min_width / cw
        crop = crop.resize((round(cw * s), round(crop.size[1] * s)), Image.LANCZOS)
    elif cw > max_width:
        s = max_width / cw
        crop = crop.resize((round(cw * s), round(crop.size[1] * s)), Image.LANCZOS)
    # pad to a sane minimum height so the VLM gets a usable aspect ratio
    if crop.size[1] < 96:
        canvas = Image.new("RGB", (crop.size[0], 96), "white")
        canvas.paste(crop, (0, (96 - crop.size[1]) // 2))
        crop = canvas
    return crop


# ---------------------------------------------------------------- deterministic line segmentation

def segment_lines(img: Image.Image, min_gap_frac: float = 0.006, min_line_frac: float = 0.012) -> list[list[int]]:
    """Find text lines by horizontal projection of an ink mask.

    Returns normalised [ymin, xmin, ymax, xmax] boxes, top to bottom. Robust to ruled notebook lines,
    because long thin horizontal strokes are removed before projecting.
    """
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    H, W = gray.shape
    # ink = dark relative to local background
    thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    # ruled notebook lines are much lighter than pen/pencil ink: keep only clearly dark pixels
    med = float(np.median(gray))
    dark = (gray < max(60.0, min(175.0, med - 55.0))).astype(np.uint8) * 255
    thr = cv2.bitwise_and(thr, dark)
    # remove any remaining long (possibly slightly slanted) horizontal rules
    horiz = np.zeros_like(thr)
    for kh in (1, 3):
        horiz = cv2.bitwise_or(horiz, cv2.morphologyEx(
            thr, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(60, W // 5), kh))))
    ink = cv2.subtract(thr, horiz)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    prof = ink.sum(axis=1) / 255.0
    if prof.max() <= 0:
        return []
    active = prof > max(2.0, 0.015 * W * 0.1)
    # close small gaps (fractions, dots of i, superscripts)
    gap = max(2, int(min_gap_frac * H))
    i = 0
    runs: list[list[int]] = []
    while i < H:
        if active[i]:
            j = i
            while j < H and (active[j] or (j + gap < H and active[j:j + gap].any())):
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1
    boxes: list[list[int]] = []
    for y0, y1 in runs:
        if (y1 - y0) < min_line_frac * H:
            continue
        cols = np.where(ink[y0:y1].sum(axis=0) > 0)[0]
        if len(cols) == 0:
            continue
        x0, x1 = int(cols.min()), int(cols.max())
        b = clamp_box([y0 / H * 1000, x0 / W * 1000, y1 / H * 1000, x1 / W * 1000])
        if b:
            boxes.append(b)
    return boxes


def boxes_sane(boxes: list[list[int] | None]) -> bool:
    """Heuristic: are VLM line boxes usable? (present, mostly top-to-bottom, not heavily overlapping)."""
    good = [b for b in boxes if b]
    if len(good) < max(1, int(0.7 * len(boxes))):
        return False
    centers = [(b[0] + b[2]) / 2 for b in good]
    inversions = sum(1 for a, b in zip(centers, centers[1:]) if b < a - 15)
    if inversions > max(1, len(centers) // 4):
        return False
    overlaps = 0
    for a, b in zip(good, good[1:]):
        inter = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        if inter > 0.6 * min(a[2] - a[0], b[2] - b[0]):
            overlaps += 1
    return overlaps <= max(1, len(good) // 3)


def struck_through(img: Image.Image, box: list[int], min_cover: float = 0.7) -> bool:
    """True when one dark stroke runs across most of the line's ink, through its middle band:
    the way students strike out a line. Short strokes ('=', '-', fraction bars inside a line) and
    light ruled lines do not count. Conservative by design: a false positive would hide real work."""
    import numpy as np
    W, H = img.size
    x0, y0, x1, y1 = box_to_px(box, W, H)
    padx = max(4, (x1 - x0) // 20)
    x0, x1 = max(0, x0 - padx), min(W, x1 + padx)
    if x1 - x0 < 40 or y1 - y0 < 8 or (x1 - x0) < 1.5 * (y1 - y0):   # not a plausible line box
        return False
    if box[2] - box[0] > 70:        # a loose box spanning several rows: can't tell a strike from text
        return False
    g = np.asarray(img.crop((x0, y0, x1, y1)).convert("L"), dtype=np.int16)
    dark = g < min(110, int(np.median(g)) - 70)   # ink only, not pale blue rules
    cols = np.where(dark.any(axis=0))[0]
    if len(cols) < 20:
        return False
    left, right = cols[0], cols[-1]
    ink_w = right - left + 1
    h = dark.shape[0]
    half = max(2, h // 25)          # thin band: tolerates a slightly slanted stroke

    def run_at(r: int) -> int:
        band = dark[max(0, r - half): r + half + 1, left:right + 1].any(axis=0)
        # longest run of ink columns, bridging pen gaps of up to 3 px
        run = cur = gap = 0
        for v in band:
            if v:
                cur = cur + 1 + gap if cur else 1
                gap = 0
            else:
                gap += 1
                if gap > 3:
                    cur = gap = 0
            run = max(run, cur)
        return run

    best, best_r = 0, 0
    for r in range(int(h * 0.25), int(h * 0.75) + 1):
        run = run_at(r)
        if run > best:
            best, best_r = run, r
    if best < min_cover * ink_w:
        return False
    # a strike is a THIN stroke: well above and below it, the row must not be equally continuous
    k = max(half + 3, int(h * 0.3))
    return not any(0 <= rr < h and run_at(rr) >= 0.5 * ink_w for rr in (best_r - k, best_r + k))
