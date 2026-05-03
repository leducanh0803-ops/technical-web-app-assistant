# 📘 Drawing Q&A

Answer natural-language questions about engineering PDFs and highlight the **exact answer location** using bounding boxes.

---

## 🚀 Overview

This project combines **OCR + Vision models** to:

* Understand technical drawings (Japanese & English)
* Answer user questions in natural language
* Visually highlight supporting evidence on the drawing

Unlike pure vision systems, this approach ensures **pixel-accurate, verifiable answers**.

---

## ⚙️ Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # Fill in URL and API_KEY
streamlit run app.py
```

---

## 🔐 Environment Variables

Create a `.env` file:

```
URL=https://your-endpoint/v1
API_KEY=your-api-key
```

* `URL`: OpenAI-compatible API endpoint
* `API_KEY`: Your API credential

---

## 🧩 Project Structure

```
drawing-qa/
├── app.py                  # Streamlit UI (entry point)
├── pipeline/
│   ├── pdf.py              # PDF → images (400 DPI, cached)
│   ├── ocr.py              # EasyOCR + CLAHE → text blocks with bboxes
│   ├── qa.py               # Vision Q&A + evidence remapping
│   └── highlight.py        # Draw bounding boxes on image
├── prompts/
│   └── qa_system.txt       # Prompt rules + output schema
├── cache/                  # Auto-generated (gitignored)
│   ├── pages/              # Cached page images (.pkl)
│   └── ocr/                # Cached OCR results (.json)
├── CHANGELOG.md            # Version history & design decisions
└── requirements.txt
```

---

## 🔄 How It Works

1. **PDF Rendering**
   Convert PDF pages into high-resolution images (400 DPI)

2. **OCR Extraction**
   Detect text + bounding boxes using EasyOCR with CLAHE preprocessing

3. **Vision Q&A**
   Send:

   * Full page image
   * Zoomed table crop
   * OCR text blocks
     → to a vision-language model

4. **Evidence Remapping**
   Match model output back to OCR blocks for accurate coordinates

5. **Highlighting**
   Draw semi-transparent bounding boxes over answer regions

---

## 💾 Caching

To improve performance and reduce cost:

| Component       | Cached | Location       |
| --------------- | ------ | -------------- |
| PDF pages       | ✅      | `cache/pages/` |
| OCR results     | ✅      | `cache/ocr/`   |
| Model responses | ❌      | —              |

---

## ♻️ Cache Invalidation

| Change                         | Action                |
| ------------------------------ | --------------------- |
| Update DPI (`pdf.py`)          | Delete `cache/pages/` |
| Update OCR settings (`ocr.py`) | Delete `cache/ocr/`   |
| New PDF (same filename)        | Delete both caches    |

---

## 📌 Key Features

* ✅ Hybrid OCR + Vision pipeline
* ✅ Pixel-accurate bounding box highlighting
* ✅ Works with Japanese & English drawings
* ✅ Table-aware reasoning (zoomed crop)
* ✅ Cost tracking per query
* ✅ File-based caching for speed

---

## ⚠️ Limitations

* Multi-page question answering not supported
* OCR may struggle with:

  * rotated text
  * superscripts
  * fragmented annotations
* Bounding box mapping depends on text similarity (may fail on heavy paraphrasing)

---

## 📈 Future Improvements

* Multi-page reasoning
* Better handling of rotated/angled text
* Vector search for semantic retrieval
* Automatic cache invalidation
* Improved OCR post-processing for tables

---

## 📚 More Details

For full design decisions, tradeoffs, and version history:
👉 See `CHANGELOG.md`

---

## 🧠 Why This Design?

* **Vision-only models** → inaccurate coordinates
* **OCR-only systems** → miss noisy drawing text

👉 This hybrid approach provides:

* Reliable answers
* Precise visual grounding

---

## 🏁 Quick Start Summary

```bash
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Upload a PDF → ask a question → get answer + highlighted evidence.

---
