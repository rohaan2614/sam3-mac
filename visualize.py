"""Visualize SAM 3 detections: masks, boxes, and scores overlaid on the image.

Run:
    python visualize.py path/to/image.jpg "your prompt"

Output:
    Saves  <image-stem>_detections.png  in the current directory and opens it.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sam3_mac

import subprocess, platform
from datetime import datetime
    

# ── colour palette for up to 8 detections ─────────────────────────────────────
COLOURS = [
    (255,  80,  80),   # red
    ( 80, 160, 255),   # blue
    ( 80, 220, 120),   # green
    (255, 200,  50),   # yellow
    (200,  80, 255),   # purple
    (255, 140,  40),   # orange
    ( 60, 220, 220),   # cyan
    (255, 120, 180),   # pink
]

MASK_ALPHA   = 0.40   # mask fill opacity
BOX_WIDTH    = 3      # bounding-box line width (px)
FONT_SIZE    = 18


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Return a PIL font – falls back to the built-in bitmap font if needed."""
    for name in ("Arial.ttf", "DejaVuSans.ttf", "Helvetica.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except (IOError, OSError):
            pass
    return ImageFont.load_default()


def overlay_results(
    pil_image: Image.Image,
    boxes: np.ndarray,
    scores: np.ndarray,
    masks: np.ndarray | None,
    prompt: str,
) -> Image.Image:
    """Draw masks, boxes and score labels onto *pil_image* and return a new image."""
    img = pil_image.convert("RGBA")
    W, H = img.size
    n = len(boxes)

    # ── 1. mask layer ──────────────────────────────────────────────────────────
    if masks is not None and len(masks):
        mask_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        mask_arr   = np.array(mask_layer)

        for i in range(n):
            r, g, b = COLOURS[i % len(COLOURS)]
            m = masks[i]                         # (H, W) bool

            # resize mask to image size if needed
            if m.shape != (H, W):
                m_img = Image.fromarray(m.astype(np.uint8) * 255).resize(
                    (W, H), Image.NEAREST
                )
                m = np.array(m_img) > 0

            alpha = int(MASK_ALPHA * 255)
            mask_arr[m] = [r, g, b, alpha]

        img = Image.alpha_composite(img, Image.fromarray(mask_arr.astype(np.uint8)))

    # ── 2. boxes + labels (on an RGB copy for cleaner drawing) ────────────────
    out_rgb = img.convert("RGB")
    draw    = ImageDraw.Draw(out_rgb, "RGBA")
    font    = _get_font(FONT_SIZE)

    for i in range(n):
        x1, y1, x2, y2 = (int(round(v)) for v in boxes[i].tolist())
        r, g, b = COLOURS[i % len(COLOURS)]

        # box outline
        draw.rectangle([x1, y1, x2, y2], outline=(r, g, b), width=BOX_WIDTH)

        # label background + text
        label = f"#{i}  {scores[i]:.2f}"
        bbox  = font.getbbox(label)                        # (left, top, right, bottom)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad   = 4
        lx, ly = x1, max(0, y1 - th - pad * 2)
        draw.rectangle(
            [lx, ly, lx + tw + pad * 2, ly + th + pad * 2],
            fill=(r, g, b, 210),
        )
        draw.text((lx + pad, ly + pad), label, fill=(255, 255, 255), font=font)

    # ── 3. header bar ─────────────────────────────────────────────────────────
    header_h = 36
    header   = Image.new("RGB", (W, header_h), (30, 30, 30))
    hd       = ImageDraw.Draw(header)
    hfont    = _get_font(FONT_SIZE - 2)
    hd.text(
        (10, (header_h - FONT_SIZE) // 2),
        f'prompt: "{prompt}"   —   {n} detection(s)',
        fill=(220, 220, 220),
        font=hfont,
    )

    final = Image.new("RGB", (W, H + header_h))
    final.paste(header, (0, 0))
    final.paste(out_rgb, (0, header_h))
    return final


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: python visualize.py <image-path> <text-prompt>")
        sys.exit(2)

    image_path = Path(sys.argv[1])
    prompt     = sys.argv[2]

    # ── patch + load model ────────────────────────────────────────────────────
    device = sam3_mac.install(device="cpu", verbose=True)
    print(f"device: {device}")

    t0 = time.perf_counter()
    model, processor = sam3_mac.build_image_model(confidence_threshold=0.5)
    print(f"model loaded in {time.perf_counter() - t0:.1f}s")

    # ── inference ─────────────────────────────────────────────────────────────
    pil = Image.open(image_path).convert("RGB")
    print(f"image: {pil.width}×{pil.height}")

    t1 = time.perf_counter()
    state = processor.set_image(pil)
    out   = processor.set_text_prompt(prompt, state)
    print(f"inference in {time.perf_counter() - t1:.1f}s")

    boxes  = out["boxes"].detach().cpu().float().numpy()
    scores = out["scores"].detach().cpu().float().numpy()
    masks  = out["masks"].detach().cpu().bool().numpy() if out.get("masks") is not None else None

    print(f"\n{len(boxes)} detection(s) for prompt={prompt!r}:")
    for i in range(len(boxes)):
        x1, y1, x2, y2 = (int(round(v)) for v in boxes[i].tolist())
        px = int(masks[i].sum()) if masks is not None else "n/a"
        print(f"  #{i}  score={scores[i]:.3f}  bbox=[{x1},{y1},{x2},{y2}]  mask_px={px}")

    # ── visualise + save ──────────────────────────────────────────────────────
    result = overlay_results(pil, boxes, scores, masks, prompt)

    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    prompt_slug  = prompt.strip().replace(" ", "_")
    out_path     = image_path.with_name(f"{image_path.stem}_{prompt_slug}_{timestamp}_detections.png")
    result.save(out_path)
    print(f"\nsaved → {out_path}")

    # try to open it automatically
    opener = {"Darwin": "open", "Linux": "xdg-open", "Windows": "start"}.get(platform.system())
    if opener:
        subprocess.run([opener, str(out_path)], check=False)


if __name__ == "__main__":
    main()