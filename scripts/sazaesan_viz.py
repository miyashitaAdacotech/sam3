"""Generate Before/After visualizations for the SAM 3 sazaesan girl-prompt test.

Runs the same inference as ``scripts/sazaesan_test.py`` and writes, at native
image resolution (so crop coordinates line up with the input):

    test/viz_before_after.png  - original (BEFORE) | detection overlay (AFTER)
    test/viz_crop_{i}.png      - per-detection original crop | masked crop

Usage (from repo root, with .venv activated):
    python scripts/sazaesan_viz.py
    python scripts/sazaesan_viz.py --prompt girl --threshold 0.3
"""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

# Distinct, high-contrast colors per detection (RGB).
COLORS: list[tuple[int, int, int]] = [
    (255, 64, 64),
    (64, 200, 255),
    (64, 255, 120),
    (255, 200, 64),
]


def _to_np(t: object) -> np.ndarray:
    # numpy has no BFloat16 dtype, so .float() before .numpy().
    return t.detach().float().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)


def _font(size: int) -> ImageFont.ImageFont:
    # ASCII-only labels, so a Latin font is enough and always present on Windows.
    for path in (r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _mask_to_2d(mask: object, size: tuple[int, int]) -> np.ndarray:
    m = np.asarray(mask)
    while m.ndim > 2:
        m = m[0]
    m = m.astype(bool)
    if m.shape != (size[1], size[0]):  # (H, W) vs PIL (W, H)
        resized = Image.fromarray((m * 255).astype(np.uint8)).resize(size)
        m = np.asarray(resized) > 127
    return m


def make_overlay(
    image: Image.Image, masks: np.ndarray, boxes: np.ndarray, scores: np.ndarray
) -> Image.Image:
    """Composite semi-transparent masks + boxes + score labels at native res."""
    base = image.convert("RGBA")
    tint = np.zeros((base.height, base.width, 4), dtype=np.uint8)
    for i, mask in enumerate(masks):
        m = _mask_to_2d(mask, base.size)
        tint[m] = (*COLORS[i % len(COLORS)], 110)
    composed = Image.alpha_composite(base, Image.fromarray(tint, "RGBA"))

    draw = ImageDraw.Draw(composed)
    font = _font(max(16, base.width // 42))
    for i, (box, score) in enumerate(zip(boxes, scores)):
        x0, y0, x1, y1 = (float(v) for v in np.asarray(box).reshape(-1)[:4])
        color = COLORS[i % len(COLORS)]
        draw.rectangle((x0, y0, x1, y1), outline=(*color, 255), width=4)
        label = f"#{i} {float(score):.2f}"
        box_xy = draw.textbbox((x0, max(0, y0)), label, font=font)
        draw.rectangle(
            (box_xy[0], box_xy[1], box_xy[2] + 6, box_xy[3] + 4), fill=(*color, 255)
        )
        draw.text((x0 + 3, max(0, y0) + 2), label, fill=(255, 255, 255, 255), font=font)
    return composed.convert("RGB")


def _labeled(img: Image.Image, text: str) -> Image.Image:
    font = _font(max(18, img.width // 26))
    bar_h = font.size + 14
    canvas = Image.new("RGB", (img.width, img.height + bar_h), (245, 245, 245))
    canvas.paste(img, (0, bar_h))
    ImageDraw.Draw(canvas).text((8, 6), text, fill=(20, 20, 20), font=font)
    return canvas


def _side_by_side(imgs: list[Image.Image], gap: int = 16) -> Image.Image:
    height = max(im.height for im in imgs)
    width = sum(im.width for im in imgs) + gap * (len(imgs) - 1)
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    x = 0
    for im in imgs:
        canvas.paste(im, (x, 0))
        x += im.width + gap
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="test/sazaesan.png")
    parser.add_argument("--prompt", default="girl")
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise SystemExit(f"image not found: {image_path}")

    use_cuda = torch.cuda.is_available()
    print(f"[load] device={'cuda' if use_cuda else 'cpu'}")
    processor = Sam3Processor(build_sam3_image_model())
    image = Image.open(image_path).convert("RGB")
    print(f"[load] image: {image_path} {image.size}")

    autocast_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if use_cuda
        else contextlib.nullcontext()
    )
    with autocast_ctx:
        state = processor.set_image(image)
        output = processor.set_text_prompt(state=state, prompt=args.prompt)

    masks = _to_np(output["masks"])
    boxes = _to_np(output["boxes"])
    scores = _to_np(output["scores"])
    if args.threshold is not None:
        keep = scores >= args.threshold
        masks, boxes, scores = masks[keep], boxes[keep], scores[keep]
    print(f"[result] prompt={args.prompt!r}  detections={len(scores)}")

    overlay = make_overlay(image, masks, boxes, scores)

    before_after = _side_by_side(
        [
            _labeled(image, "BEFORE (input)"),
            _labeled(overlay, f'AFTER (prompt="{args.prompt}", {len(scores)} detected)'),
        ]
    )
    ba_path = image_path.with_name("viz_before_after.png")
    before_after.save(ba_path)
    print(f"[save] {ba_path}")

    for i, (box, score) in enumerate(zip(boxes, scores)):
        x0, y0, x1, y1 = (int(v) for v in np.asarray(box).reshape(-1)[:4])
        pad = 8
        region = (max(0, x0 - pad), max(0, y0 - pad), min(image.width, x1 + pad), min(image.height, y1 + pad))
        crop = _side_by_side(
            [
                _labeled(image.crop(region), "BEFORE"),
                _labeled(overlay.crop(region), f"AFTER  #{i}  score={float(score):.2f}"),
            ]
        )
        crop_path = image_path.with_name(f"viz_crop_{i}.png")
        crop.save(crop_path)
        print(f"[save] {crop_path}")


if __name__ == "__main__":
    main()
