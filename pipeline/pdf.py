"""
pipeline/pdf.py
Render each PDF page to a 400 DPI PIL Image.
"""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import List

import fitz  # PyMuPDF
from PIL import Image

CACHE_DIR = Path("cache/pages")
DPI = 400
SCALE = DPI / 72  # fitz native unit is 72 DPI


def _page_cache_path(pdf_path: Path, page_index: int) -> Path:
    key = hashlib.md5(f"{pdf_path.resolve()}:{page_index}".encode()).hexdigest()
    return CACHE_DIR / f"{key}.pkl"


def render_page(pdf_path: Path, page_index: int, use_cache: bool = True) -> Image.Image:
    cache_path = _page_cache_path(pdf_path, page_index)
    if use_cache and cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    doc = fitz.open(str(pdf_path))
    page = doc[page_index]
    mat = fitz.Matrix(SCALE, SCALE)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    doc.close()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(img, f)

    return img


def render_all(pdf_path: Path, use_cache: bool = True) -> List[Image.Image]:
    doc = fitz.open(str(pdf_path))
    n_pages = len(doc)
    doc.close()
    return [render_page(pdf_path, i, use_cache) for i in range(n_pages)]