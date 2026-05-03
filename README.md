# Drawing Q&A

Answer natural-language questions about engineering PDFs with bounding-box evidence highlights.

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env   # fill in URL and API_KEY
streamlit run app.py
```

## .env
```
URL=https://your-endpoint/v1
API_KEY=your-api-key
```

## Structure
```
drawing-qa/
├── app.py                  # Streamlit UI
├── pipeline/
│   ├── pdf.py              # PDF → PIL images (400 DPI, cached)
│   ├── ocr.py              # EasyOCR + CLAHE preprocessing → Block list
│   ├── qa.py               # Vision model Q&A + evidence remapping
│   └── highlight.py        # Per-block bbox overlay
├── prompts/
│   └── qa_system.txt       # System prompt
├── cache/                  # Auto-created, gitignored
│   ├── pages/              # Rendered page images (.pkl)
│   └── ocr/                # OCR block JSON per page
├── CHANGELOG.md
└── requirements.txt
```

## Notes
- Delete `cache/pages/` if you change DPI in `pdf.py`
- Delete `cache/ocr/` if you change OCR params in `ocr.py`
- See `CHANGELOG.md` for full version history
