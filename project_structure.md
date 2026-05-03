# Drawing Q&A — Project Structure

```
drawing-qa/
│
├── app.py                        # Streamlit entry point
│
├── pipeline/
│   ├── __init__.py
│   ├── pdf.py                    # PDF → page images (PyMuPDF, 400 DPI, pickle cache)
│   ├── ocr.py                    # EasyOCR + CLAHE preprocessing → Block list with bboxes
│   ├── qa.py                     # Vision model Q&A + 3-pass evidence remapping
│   └── highlight.py              # Per-block semi-transparent bbox overlay
│
├── prompts/
│   └── qa_system.txt             # System prompt (answer schema + evidence rules)
│
├── cache/                        # Auto-created, gitignored
│   ├── pages/                    # Rendered page images (.pkl, keyed by file+page hash)
│   └── ocr/                      # Per-page OCR block JSON (keyed by image hash)
│
├── .env                          # Runtime secrets — never committed
├── .env.example                  # Template: URL, API_KEY
├── .gitignore
├── requirements.txt
├── README.md
├── CHANGELOG.md                  # Full version history + decision log
└── project_structure.md          # This file
```

---

## Module Responsibilities

| File | Input | Output | Cache |
|---|---|---|---|
| `pipeline/pdf.py` | PDF path + page index | `PIL.Image` at 400 DPI | `cache/pages/*.pkl` |
| `pipeline/ocr.py` | `PIL.Image` | `List[Block]` with bboxes | `cache/ocr/*.json` |
| `pipeline/qa.py` | question + image + blocks | `{answer, evidence, cost_usd}` | none |
| `pipeline/highlight.py` | image + evidence blocks | annotated `PIL.Image` (RGBA) | none |

---

## Shared Data Contract

```python
Block = {
    "type":  str,              # always "line" (EasyOCR line-level output)
    "text":  str,              # raw OCR text
    "bbox":  [x0, y0, x1, y1] # pixels, relative to 400 DPI page image
}

QAResult = {
    "answer":   str,           # concise factual answer from the model
    "evidence": List[Block],   # remapped OCR blocks with valid bboxes
    "cost_usd": float          # estimated API spend for this query
}
```

All coordinate math stays in **400 DPI pixel space** throughout. No unit conversion between stages.

---

## Environment Variables (`.env`)

```
URL=https://your-endpoint/v1    # OpenAI-compatible base URL
API_KEY=your-api-key            # API key for the endpoint
```

---

## Cache Invalidation Rules

| Change made | Cache to delete |
|---|---|
| DPI changed in `pdf.py` | `cache/pages/` |
| OCR params changed in `ocr.py` | `cache/ocr/` |
| Different PDF uploaded with same filename | `cache/pages/` + `cache/ocr/` |
| Prompt or model changed in `qa.py` | none (no LLM response cache) |

---

## Dependencies

| Package | Purpose |
|---|---|
| `pymupdf` | PDF rasterisation |
| `easyocr` | OCR — Japanese + English, CPU/GPU |
| `opencv-python` | CLAHE preprocessing before OCR |
| `torch` | EasyOCR backend + GPU detection |
| `openai` | OpenAI-compatible API client |
| `streamlit` | Web UI |
| `Pillow` | Image manipulation + highlight overlay |
| `numpy` | Array ops for OCR input |
| `python-dotenv` | `.env` loading |

---

## Key Design Decisions (summary — full reasoning in `CHANGELOG.md`)

| Decision | Rationale |
|---|---|
| OCR + Vision hybrid | Vision alone hallucinates coordinates; OCR alone misses noisy drawing text |
| EasyOCR over PaddleOCR | PaddleOCR broken on Python 3.13 / Windows (oneDNN crash, no 2.6.2 wheel) |
| CLAHE preprocessing | Improves local contrast on small annotations before OCR |
| 400 DPI render | Sharper small text; needed for reliable OCR on spec tables |
| Dual image prompt | Full page + 2× zoomed table crop — model can't read 6px table text at full scale |
| Evidence remapping | Model bbox coordinates are unreliable; remap via text match to OCR block bboxes |
| Table-scoped search | Bottom 55% of image scoped first to avoid false matches with drawing body text |
| Per-block highlight | Union bbox covered entire table; individual rects are precise |