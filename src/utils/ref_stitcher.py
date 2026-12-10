"""Multi-character reference image stitcher for multi_char_edit panels."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PIL import Image


def stitch_references(
    image_paths: Sequence[str | Path],
    target_h: int = 768,
    gap: int = 16,
    bg_color: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Resize multiple character anchor sheets to equal height and stitch side-by-side.

    Adds a clean white gap between sheets so image-editing pipelines keep left/right
    character identities separated without bleeding outfits together.
    """
    if not image_paths:
        raise ValueError("stitch_references requires at least one image path")
    if target_h <= 0:
        raise ValueError(f"target_h must be positive, got {target_h}")

    resized: list[Image.Image] = []
    for raw_path in image_paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"Anchor image not found: {path}")
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            ratio = target_h / rgb.height
            new_w = max(1, int(round(rgb.width * ratio)))
            resized.append(rgb.resize((new_w, target_h), Image.Resampling.LANCZOS))

    total_gap = gap * max(0, len(resized) - 1)
    total_w = sum(im.width for im in resized) + total_gap
    canvas = Image.new("RGB", (total_w, target_h), bg_color)

    cursor_x = 0
    for idx, im in enumerate(resized):
        canvas.paste(im, (cursor_x, 0))
        cursor_x += im.width + (gap if idx < len(resized) - 1 else 0)

    return canvas
