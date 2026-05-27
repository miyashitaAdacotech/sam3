"""
SAM 3 sazaesan test — "girl" prompt on test/sazaesan.png.

Usage (from repo root, with .venv activated):
    python scripts/sazaesan_test.py
    python scripts/sazaesan_test.py --prompt "girl" --threshold 0.5
    python scripts/sazaesan_test.py --image test/sazaesan.png --prompt "woman"

Output:
    test/sazaesan_out.png   (overlay with masks + boxes + scores)
    test/sazaesan_out.json  (raw boxes/scores)
"""

import argparse
import contextlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model


def overlay(image: Image.Image, masks, boxes, scores, prompt: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(image.width / 100, image.height / 100), dpi=100)
    ax.imshow(image)
    ax.set_title(f'prompt: "{prompt}"  /  detected: {len(masks)}')
    ax.axis("off")

    rng = np.random.default_rng(0)
    for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
        color = rng.random(3)
        m = np.asarray(mask).astype(bool)
        if m.ndim == 3:
            m = m[0]
        rgba = np.zeros((*m.shape, 4))
        rgba[m] = [*color, 0.5]
        ax.imshow(rgba)
        x0, y0, x1, y1 = [float(v) for v in np.asarray(box).reshape(-1)[:4]]
        ax.add_patch(
            patches.Rectangle(
                (x0, y0), x1 - x0, y1 - y0,
                linewidth=2, edgecolor=color, facecolor="none",
            )
        )
        ax.text(
            x0, max(0, y0 - 4),
            f"#{i} {float(score):.2f}",
            color="white",
            fontsize=10,
            bbox=dict(facecolor=color, alpha=0.7, pad=2, edgecolor="none"),
        )

    fig.tight_layout(pad=0)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="test/sazaesan.png")
    parser.add_argument("--prompt", default="girl")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Score threshold; keep all if not given.",
    )
    parser.add_argument("--out-image", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise SystemExit(f"image not found: {image_path}")

    out_image = Path(args.out_image) if args.out_image else image_path.with_name(
        image_path.stem + "_out.png"
    )
    out_json = Path(args.out_json) if args.out_json else image_path.with_name(
        image_path.stem + "_out.json"
    )

    use_cuda = torch.cuda.is_available()
    print(f"[load] device={'cuda' if use_cuda else 'cpu'}")
    model = build_sam3_image_model()
    processor = Sam3Processor(model)

    image = Image.open(image_path).convert("RGB")
    print(f"[load] image: {image_path} {image.size}")

    # SAM 3 ships bf16 checkpoint weights, so inference must run under a bf16
    # autocast context (see examples/sam3_image_predictor_example.ipynb), else
    # ViT MLP linears hit "mat1 and mat2 must have the same dtype".
    autocast_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if use_cuda
        else contextlib.nullcontext()
    )
    with autocast_ctx:
        state = processor.set_image(image)
        output = processor.set_text_prompt(state=state, prompt=args.prompt)

    masks = output["masks"]
    boxes = output["boxes"]
    scores = output["scores"]

    # .float() first: numpy has no BFloat16 dtype, and autocast leaves outputs
    # in bf16.
    def to_np(t):
        return t.detach().float().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)

    masks_np = to_np(masks)
    boxes_np = to_np(boxes)
    scores_np = to_np(scores)

    if args.threshold is not None:
        keep = scores_np >= args.threshold
        masks_np = masks_np[keep]
        boxes_np = boxes_np[keep]
        scores_np = scores_np[keep]

    print(f"[result] prompt={args.prompt!r}  detections={len(scores_np)}")
    for i, (b, s) in enumerate(zip(boxes_np, scores_np)):
        print(f"  #{i} score={float(s):.3f}  box={[round(float(v), 1) for v in b]}")

    overlay(image, masks_np, boxes_np, scores_np, args.prompt, out_image)
    out_json.write_text(
        json.dumps(
            {
                "image": str(image_path),
                "prompt": args.prompt,
                "boxes": boxes_np.tolist(),
                "scores": scores_np.tolist(),
                "count": int(len(scores_np)),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[save] {out_image}")
    print(f"[save] {out_json}")


if __name__ == "__main__":
    main()
