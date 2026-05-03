from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path
from typing import List

import streamlit as st
from dotenv import load_dotenv
from PIL import Image

from pipeline.ocr import Block

load_dotenv()

SYSTEM_PROMPT_PATH = Path("prompts/qa_system.txt")
MODEL = "gemini-3-flash"
MAX_TOKENS = 1024


# =========================
# IMAGE HELPERS
# =========================
def _encode_image(img: Image.Image, quality: int = 90) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def _crop_table_region(img: Image.Image) -> Image.Image:
    w, h = img.size
    cropped = img.crop((0, int(h * 0.60), w, h))
    return cropped.resize((cropped.width * 2, cropped.height * 2), Image.LANCZOS)


def _load_system_prompt() -> str:
    return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")


# =========================
# EVIDENCE REMAPPING
# =========================

def _remap_evidence(raw_evidence: list, blocks: List[Block], img_height: int) -> List[Block]:
    final = []
    seen = set()

    def _is_table_block(b: Block) -> bool:
        return b["bbox"][1] >= img_height * 0.55

    table_blocks = [b for b in blocks if _is_table_block(b)]
    search_space = table_blocks if table_blocks else blocks

    def _valid_token(t: str) -> bool:
        return len(t) >= 2

    def _tokenize(text: str):
        return [t for t in re.split(r"[\s/,\-]+", text.lower()) if _valid_token(t)]

    def _same_row(a: Block, b: Block, tol: int = 20):
        ay = (a["bbox"][1] + a["bbox"][3]) / 2
        by = (b["bbox"][1] + b["bbox"][3]) / 2
        return abs(ay - by) <= tol

    def _row_blocks(match: Block):
        return [b for b in search_space if _same_row(match, b)]

    def _add(b: Block):
        key = tuple(b["bbox"])
        if key not in seen:
            seen.add(key)
            final.append(b)

    for ev in raw_evidence:
        ev_text = str(ev.get("text", "")).strip().lower()
        if not ev_text:
            continue

        # 🔥 PASS 1 — STRICT SUBSTRING (Search EVERYWHERE)
        found_any = False
        for b in blocks:
            b_text = b["text"].lower()
            if ev_text in b_text or b_text in ev_text:
                _add(b)
                found_any = True
                if _is_table_block(b):
                    for rb in _row_blocks(b):
                        _add(rb)
        if found_any:
            continue

        # 🔥 PASS 2 — STRONG TOKEN MATCH (Table Focus)
        tokens_a = set(_tokenize(ev_text))
        best_match = None
        best_score = 0

        for b in search_space:
            tokens_b = set(_tokenize(b["text"]))
            overlap = tokens_a & tokens_b
            if len(overlap) > best_score:
                best_score = len(overlap)
                best_match = b

        if best_score >= 2:
            _add(best_match)
            if _is_table_block(best_match):
                for rb in _row_blocks(best_match):
                    _add(rb)
            continue

        # 🔥 PASS 3 — NEIGHBOR MERGE (For split OCR like '4-' and 'ø11')
        # We only get here if Pass 1 & 2 failed completely.
        for i, b in enumerate(search_space):
            if i + 1 < len(search_space):
                next_b = search_space[i + 1]
                if _same_row(b, next_b, tol=15):
                    combined_text = (b["text"] + next_b["text"]).lower()
                    # Check if the combined text contains the evidence or tokens
                    if ev_text in combined_text or (set(_tokenize(combined_text)) & tokens_a):
                        _add(b)
                        _add(next_b)
                        found_any = True

        if found_any:
            continue

    return final
# =========================
# MAIN QA FUNCTION
# =========================
def ask(question: str, img: Image.Image, blocks: List[Block]) -> dict:
    import openai

    client = openai.OpenAI(
        base_url=os.environ["URL"],
        api_key=os.environ["API_KEY"],
    )

    table_crop = _crop_table_region(img)
    blocks_json = json.dumps(blocks, ensure_ascii=False)

    user_content = [
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{_encode_image(img)}",
                "detail": "high",
            },
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{_encode_image(table_crop)}",
                "detail": "high",
            },
        },
        {
            "type": "text",
            "text": (
                "The second image is a zoomed crop of the specification table.\n\n"
                f"OCR blocks:\n{blocks_json}\n\n"
                f"Question: {question}\n\n"
                "Respond ONLY in JSON with:\n"
                "{ 'answer': str, 'evidence': [{'text': str}] }\n\n"
                "IMPORTANT: Evidence text must EXACTLY match OCR blocks."
            ),
        },
    ]

    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[
            {"role": "system", "content": _load_system_prompt()},
            {"role": "user", "content": user_content},
        ],
    )

    raw = response.choices[0].message.content or ""

    # clean markdown
    raw = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    raw = re.sub(r"\s*```$", "", raw)

    try:
        parsed = json.loads(raw)
    except Exception as e:
        st.error(f"JSON parse error: {e}")
        parsed = {"answer": raw, "evidence": []}

    usage = getattr(response, "usage", None)
    cost = 0.0
    if usage:
        cost = (
            usage.prompt_tokens / 1_000_000 * 5.0
            + usage.completion_tokens / 1_000_000 * 15.0
        )

    return {
        "answer": parsed.get("answer", ""),
        "evidence": _remap_evidence(parsed.get("evidence", []), blocks, img.height),
        "cost_usd": round(cost, 5),
    }