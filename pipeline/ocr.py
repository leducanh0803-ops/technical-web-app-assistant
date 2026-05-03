"""
pipeline/ocr.py
Extract structured text blocks with bounding boxes from a PIL Image using PaddleOCR.
"""

from __future__ import annotations
import hashlib
import json
import logging
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from PIL import Image
import easyocr

CACHE_DIR = Path("../cache/ocr")
Block = dict

logging.getLogger("easyocr").setLevel(logging.ERROR)

_reader = None


def _get_reader():
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(
            ["ja", "en"],
            gpu=torch.cuda.is_available(),
            verbose=False
        )
    return _reader


def _preprocess(img_pil: Image.Image) -> np.ndarray:
    img = np.array(img_pil.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _image_hash(img: Image.Image) -> str:
    arr = np.array(img.convert("L").resize((64, 64)))
    return hashlib.md5(arr.tobytes()).hexdigest()


def _cache_path(img: Image.Image) -> Path:
    return CACHE_DIR / f"{_image_hash(img)}.json"


def extract_blocks(img: Image.Image, use_cache: bool = True) -> List[Block]:
    cache_file = _cache_path(img)
    if use_cache and cache_file.exists():
        with open(cache_file, encoding="utf-8") as f:
            return json.load(f)

    arr = _preprocess(img)
    raw = _get_reader().readtext(
        arr,
        detail=1,
        paragraph=False,
        text_threshold=0.5,
        low_text=0.3,
        link_threshold=0.3,
        canvas_size=2560,
        mag_ratio=1.5,
    )

    blocks: List[Block] = []
    for quad, text, _conf in raw:
        if not text or not text.strip():
            continue
        xs = [p[0] for p in quad]
        ys = [p[1] for p in quad]
        blocks.append({
            "type": "line",
            "text": text.strip(),
            "bbox": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
        })

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(blocks, f, ensure_ascii=False, indent=2)

    return blocks