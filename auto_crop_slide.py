"""
auto_crop_slide.py
==================
Automatically detects and crops the PowerPoint slide canvas from a
full-screen screenshot taken while presenting in the slide *editing* view.

Strategy
--------
The slide canvas, when shown inside the PowerPoint editing interface, forms
the single largest *filled* rectangle visible in the image.  We detect it via:

  1. Canny edge detection  (finds all edges in the image)
  2. Contour + approxPolyDP  (finds polygons; slide canvas → exactly 4 corners)
  3. Filling-ratio filter  (only solid rectangles; fill ≈ 1.0)
  4. Aspect-ratio filter  (candidate must be close to 16:9 or 4:3)
  5. Size filter  (candidate must cover 8 – 95 % of total screen area)

This approach works regardless of:
  - PowerPoint theme / Office version
  - Zoom level  (e.g. 108 %, 113 %, …)
  - Slide aspect ratio (16:9 or 4:3)
  - Left thumbnail-panel width / right annotation-panel visibility

Usage
-----
    python auto_crop_slide.py <input_image> [output_image]
    python auto_crop_slide.py slides/

    # programmatic
    from auto_crop_slide import crop_slide_from_screenshot
    cropped = crop_slide_from_screenshot("screenshot.png")

Requirements
------------
    pip install opencv-python-headless numpy
"""

import sys
import random
import cv2
import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# Core detection
# ---------------------------------------------------------------------------

SUPPORTED_ASPECTS = [16 / 9, 4 / 3]   # modern 16:9 and classic 4:3
ASPECT_TOLERANCE  = 0.12               # ±12 % of the target ratio
BLACK_THRESHOLD   = 20                 # pixel mean below this → "black" border row/col
MAX_BORDER_FRAC   = 0.10               # don't strip more than 10 % from any edge


def _strip_black_borders(gray: np.ndarray) -> tuple[int, int, int, int]:
    """
    Detect contiguous black rows/columns at each edge (from screen-recording
    padding) and return how many pixels to strip: (top, bottom, left, right).
    """
    h, w = gray.shape
    max_v = int(h * MAX_BORDER_FRAC)
    max_h = int(w * MAX_BORDER_FRAC)

    top = 0
    for i in range(max_v):
        if np.mean(gray[i, :]) > BLACK_THRESHOLD:
            break
        top = i + 1

    bottom = 0
    for i in range(h - 1, h - 1 - max_v, -1):
        if np.mean(gray[i, :]) > BLACK_THRESHOLD:
            break
        bottom = h - i

    left = 0
    for j in range(max_h):
        if np.mean(gray[:, j]) > BLACK_THRESHOLD:
            break
        left = j + 1

    right = 0
    for j in range(w - 1, w - 1 - max_h, -1):
        if np.mean(gray[:, j]) > BLACK_THRESHOLD:
            break
        right = w - j

    return top, bottom, left, right


def _score_aspect(aspect: float) -> float:
    """Return how close 'aspect' is to a known slide ratio (0 = no match, 1 = perfect)."""
    best = min(abs(aspect - a) / a for a in SUPPORTED_ASPECTS)
    return max(0.0, 1.0 - best / ASPECT_TOLERANCE)


def detect_slide_bbox(img: np.ndarray) -> tuple[int, int, int, int] | None:
    """
    Find the slide canvas bounding box inside a PowerPoint screenshot.

    Parameters
    ----------
    img : np.ndarray
        BGR image (as returned by cv2.imread).

    Returns
    -------
    (x, y, w, h) of the slide canvas, or None if not found.
    """
    h, w = img.shape[:2]
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ---- strip black recording borders ------------------------------------
    strip_t, strip_b, strip_l, strip_r = _strip_black_borders(gray)
    if strip_t or strip_b or strip_l or strip_r:
        gray = gray[strip_t:h - strip_b if strip_b else h,
                     strip_l:w - strip_r if strip_r else w]
    ih, iw = gray.shape  # inner dimensions (after border strip)

    # ---- edge detection ---------------------------------------------------
    edges  = cv2.Canny(gray, 20, 60)
    kernel = np.ones((3, 3), np.uint8)
    edges  = cv2.dilate(edges, kernel, iterations=1)

    # ---- contour analysis -------------------------------------------------
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    best_score = -1.0
    best_bbox  = None

    for cnt in contours:
        peri  = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        cx, cy, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch

        # ---- filters ------------------------------------------------------
        # 1. Must be a quadrilateral (4 corners)
        if len(approx) != 4:
            continue

        # 2. Must cover a reasonable fraction of the (inner) image
        area_ratio = area / (iw * ih)
        if not (0.08 <= area_ratio <= 0.95):
            continue

        # 3. Reject window/desktop boundaries: in editing view the slide
        #    never spans the full height (ribbon + status-bar always exist)
        margin_t = cy / ih
        margin_b = (ih - cy - ch) / ih
        if margin_t < 0.02 and margin_b < 0.02:
            continue

        # 3. Must be a nearly solid (filled) rectangle
        fill = cv2.contourArea(cnt) / area
        if fill < 0.85:
            continue

        # 4. Aspect ratio must match a known slide format
        aspect = cw / ch
        ascore = _score_aspect(aspect)
        if ascore <= 0:
            continue

        # ---- combined score (prefer larger & better aspect match) ---------
        score = area_ratio * ascore
        if score > best_score:
            best_score = score
            best_bbox  = (cx, cy, cw, ch)

    # ---- map coordinates back to original image ---------------------------
    if best_bbox is not None:
        cx, cy, cw, ch = best_bbox
        best_bbox = (cx + strip_l, cy + strip_t, cw, ch)

    return best_bbox


# ---------------------------------------------------------------------------
# Convenience crop function
# ---------------------------------------------------------------------------

def crop_slide_from_screenshot(
    image_path: str | Path,
    padding: int = 0,
) -> np.ndarray | None:
    """
    Load a screenshot and return a cropped ndarray of the slide canvas.

    Parameters
    ----------
    image_path : path-like
        Path to the screenshot file.
    padding : int
        Pixels to shave from each edge after cropping (removes border artefacts).

    Returns
    -------
    Cropped BGR ndarray, or None if the slide could not be detected.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    bbox = detect_slide_bbox(img)
    if bbox is None:
        return None

    x, y, cw, ch = bbox
    ih, iw = img.shape[:2]

    x1 = max(x + padding, 0)
    y1 = max(y + padding, 0)
    x2 = min(x + cw - padding, iw)
    y2 = min(y + ch - padding, ih)

    return img[y1:y2, x1:x2]


# ---------------------------------------------------------------------------
# YOLO training-data generation
# ---------------------------------------------------------------------------

def _bbox_to_yolo(x: int, y: int, w: int, h: int, img_w: int, img_h: int) -> str:
    """Convert pixel bbox (x, y, w, h) to YOLO normalised format: '0 xc yc w h'."""
    xc = (x + w / 2) / img_w
    yc = (y + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    return f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}"


def _generate_yolo_dataset(
    input_dir: Path,
    dataset_dir: Path,
    split: float = 0.9,
    seed: int = 42,
) -> None:
    """Scan *input_dir* for images, run CV detection, and build a YOLO dataset."""
    files = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        print(f"No images found in {input_dir}")
        sys.exit(1)

    # ---- detect slides -----------------------------------------------------
    samples: list[tuple[Path, tuple[int, int, int, int], int, int]] = []
    fail_count = 0
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"[skip]  Cannot read: {f}")
            fail_count += 1
            continue
        bbox = detect_slide_bbox(img)
        if bbox is None:
            print(f"[fail]  No slide detected: {f}")
            fail_count += 1
            continue
        ih, iw = img.shape[:2]
        samples.append((f, bbox, iw, ih))

    print(f"\nDetected {len(samples)}/{len(files)} slides ({fail_count} failed)")
    if not samples:
        print("Nothing to write.")
        sys.exit(1)

    # ---- shuffle & split ---------------------------------------------------
    rng = random.Random(seed)
    rng.shuffle(samples)
    split_idx = int(len(samples) * split)
    splits = {"train": samples[:split_idx], "val": samples[split_idx:]}

    # ---- create directories ------------------------------------------------
    for part in ("train", "val"):
        (dataset_dir / "images" / part).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / part).mkdir(parents=True, exist_ok=True)

    # ---- write symlinks + labels -------------------------------------------
    for part, part_samples in splits.items():
        for path, bbox, iw, ih in part_samples:
            stem = path.stem
            ext = path.suffix
            sym = dataset_dir / "images" / part / (stem + ext)
            if not sym.exists():
                sym.symlink_to(path.resolve())
            label = dataset_dir / "labels" / part / (stem + ".txt")
            label.write_text(_bbox_to_yolo(*bbox, iw, ih) + "\n")

    # ---- write dataset.yaml ------------------------------------------------
    yaml_path = dataset_dir / "dataset.yaml"
    yaml_path.write_text(
        f"path: {dataset_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"\n"
        f"names:\n"
        f"  0: slide\n"
    )

    print(f"Train: {len(splits['train'])}  Val: {len(splits['val'])}")
    print(f"Dataset written to {dataset_dir.resolve()}")
    print(f"YAML: {yaml_path.resolve()}")


def _yolo_main(args: list[str]) -> None:
    """Parse CLI args for the 'yolo' subcommand and generate the dataset."""
    if not args:
        print("Usage: python auto_crop_slide.py yolo <input_dir> [dataset_dir] [--split 0.9] [--seed 42]")
        sys.exit(1)

    input_dir = Path(args[0])
    dataset_dir: Path | None = None
    split = 0.9
    seed = 42

    i = 1
    while i < len(args):
        if args[i] == "--split":
            split = float(args[i + 1])
            i += 2
        elif args[i] == "--seed":
            seed = int(args[i + 1])
            i += 2
        elif dataset_dir is None:
            dataset_dir = Path(args[i])
            i += 1
        else:
            print(f"Unknown argument: {args[i]}")
            sys.exit(1)

    if dataset_dir is None:
        dataset_dir = input_dir / "yolo_dataset"

    _generate_yolo_dataset(input_dir, dataset_dir, split=split, seed=seed)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _process_file(input_path: Path, output_path: Path) -> bool:
    img = cv2.imread(str(input_path))
    if img is None:
        print(f"[skip]  Cannot read: {input_path}")
        return False

    bbox = detect_slide_bbox(img)
    if bbox is None:
        print(f"[fail]  No slide detected: {input_path}")
        return False

    x, y, cw, ch = bbox
    aspect = cw / ch
    print(f"[ok]    {input_path.name}  slide=({x},{y},{cw},{ch})  aspect={aspect:.2f}")

    cropped = img[y:y+ch, x:x+cw]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cropped)
    return True


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def main(args: list[str]):
    if not args:
        print("Usage:")
        print("  python auto_crop_slide.py <image_file> [output_file]")
        print("  python auto_crop_slide.py <input_dir>  [output_dir]")
        print("  python auto_crop_slide.py yolo <input_dir> [dataset_dir] [--split 0.9] [--seed 42]")
        sys.exit(1)

    if args[0] == "yolo":
        _yolo_main(args[1:])
        return

    src = Path(args[0])
    dst = Path(args[1]) if len(args) > 1 else None

    if src.is_dir():
        out_dir = dst or src / "cropped"
        files   = [p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS]
        ok = sum(
            _process_file(f, out_dir / f.name)
            for f in sorted(files)
        )
        print(f"\n{ok}/{len(files)} slides cropped → {out_dir}")
    else:
        out = dst or src.with_stem(src.stem + "_slide")
        _process_file(src, out)


if __name__ == "__main__":
    main(sys.argv[1:])
