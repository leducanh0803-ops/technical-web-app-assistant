"""
pipeline/highlight.py
Draw a highlight rectangle for EACH evidence block individually.
Avoids merging all blocks into one giant union bbox.
"""
from __future__ import annotations

from typing import List

from PIL import Image, ImageDraw, ImageFont

from pipeline.ocr import Block

FILL    = (0, 200, 80, 60)    # semi-transparent green fill
BORDER  = (0, 160, 50, 230)   # solid green border
BORDER_W = 2
PADDING  = 4                  # px padding around each individual bbox


def draw_highlight(img: Image.Image, evidence: List[Block]) -> Image.Image:
    """
    Returns a new RGBA image with one highlight rectangle per evidence block.
    """
    if not evidence:
        return img.convert("RGBA")

    base    = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw    = ImageDraw.Draw(overlay)

    for block in evidence:
        x0, y0, x1, y1 = block["bbox"]
        x0 = max(0, x0 - PADDING)
        y0 = max(0, y0 - PADDING)
        x1 = min(img.width,  x1 + PADDING)
        y1 = min(img.height, y1 + PADDING)

        # Fill
        draw.rectangle([x0, y0, x1, y1], fill=FILL)
        # Border
        for i in range(BORDER_W):
            draw.rectangle([x0 - i, y0 - i, x1 + i, y1 + i], outline=BORDER)

    return Image.alpha_composite(base, overlay)