# Drawing Q&A — Decision Log & Tradeoffs

> This section summarises the *why* behind the architecture. Individual version diffs are in the changelog below.

---

## Problem & Constraints

Build a system that answers natural-language questions about Japanese/English engineering PDFs and highlights the **exact location** of the answer on the drawing. One week, $20 API budget, standard Windows laptop (Python 3.13, CPU-only).

---

## Core Architecture Decisions

### 1. Hybrid pipeline (OCR + Vision model) — not pure Vision
**Decision:** Extract text blocks with bounding boxes first (OCR), then pass both the image *and* the structured block list to the vision model.

**Why not pure vision?** A vision model alone can answer questions but cannot reliably return pixel-accurate bounding boxes. It hallucinates coordinates.

**Why not pure OCR+RAG?** OCR on engineering drawings is noisy — leader lines, rotated text, superscripts, split tokens. Pure text retrieval misses too much.

**Tradeoff:** Two-stage pipeline adds latency and complexity, but gives us grounded, verifiable evidence locations.

---

### 2. EasyOCR over PaddleOCR
**Decision:** Switched from PaddleOCR to EasyOCR at v0.5.

**Why:** PaddleOCR 2.x requires Python ≤ 3.12. PaddleOCR 3.x ships a broken oneDNN static inference runner on Windows that cannot be disabled via environment flags — the fix requires a version of paddlepaddle (2.6.2) that has no wheel for Python 3.13. EasyOCR has no native backend dependencies, supports `["ja", "en"]` natively, and runs on Python 3.13 CPU without modification.

**Tradeoff:** EasyOCR is slower on large pages than PaddleOCR would be with a working install. Mitigated by per-page JSON caching — OCR runs once per page.

---

### 3. CLAHE preprocessing before OCR
**Decision:** Convert to grayscale and apply CLAHE (Contrast Limited Adaptive Histogram Equalization) before passing to EasyOCR.

**Why:** Engineering drawings have large white areas with fine black lines and small text. Global contrast is already high, but local contrast around small annotations (tolerances, datum labels) is poor. CLAHE normalises local contrast tile-by-tile, improving detection of small text without blowing out high-contrast regions.

**Tradeoff:** Adds a `cv2` + `torch` dependency. On GPU, negligible cost. On CPU, adds ~0.3s per page — acceptable given caching.

---

### 4. Dual-image prompt (full page + zoomed table crop)
**Decision:** Send two images to the vision model — the full page for spatial context, and a 2× zoomed crop of the bottom 40% where spec tables live.

**Why:** At full-page scale (even 400 DPI), spec table text is 6–8px tall in the JPEG sent to the model. The model reads it unreliably, returning "Not found" for valid table queries. The zoom crop makes table text legible at the cost of one extra image token.

**Tradeoff:** ~30% higher token cost per query. Justified — table queries are the most common and highest-value use case for this drawing type.

---

### 5. Evidence remapping (model → OCR blocks)
**Decision:** Never trust the model's returned bounding boxes. Instead, use the model's evidence *text* to look up the original OCR block and use *that* block's bbox.

**Why:** Vision models hallucinate coordinates. Even when the text answer is correct, returned pixel coordinates are approximate at best, wrong at worst. OCR blocks have precise coordinates from the actual rasterised page.

**Tradeoff:** Remapping can fail if the model paraphrases the evidence text instead of copying it verbatim. Mitigated by a 3-pass matching strategy (exact substring → scored token overlap → neighbour merge) with a table-region-scoped fallback.

---

### 6. Table-scoped search space in remapping
**Decision:** `_remap_evidence` first restricts its search to blocks in the bottom 55% of the image (where spec tables are), falling back to all blocks only if the table region yields nothing.

**Why:** Most questions are about spec table values. Searching all blocks first caused false matches — e.g. a dimension `"18"` in the drawing body matching `"FRAME NO. 18"` in the table, or vice versa.

**Tradeoff:** Questions about drawing body annotations (dimensions on leader lines) are slightly harder to match since they live outside the table region. Pass 1 still searches all blocks for substring matches, so body annotations are not excluded — only the token-overlap passes are table-scoped.

---

### 7. Row expansion (label → value)
**Decision:** When a matched block looks like a table label, automatically include all blocks on the same horizontal row (same y-center ± 20px, x to the right).

**Why:** OCR splits table rows into separate blocks — `[RATIO]` and `[1/80 1/100 1/120]` are two distinct blocks. The model references the label; without expansion, only the label cell is highlighted.

**Tradeoff:** Row expansion on non-label blocks caused over-highlighting (v0.12 bug — matching `"18"` from a drawing dimension then pulling in the entire spec row). Fixed in v0.15 by gating expansion behind a label-block check, then superseded in v0.16 by the full rewrite which uses best-score token matching with a threshold of ≥ 2 overlapping tokens before any expansion fires.

---

### 8. Cost tracking, caching, no user-facing API key
**Decision:** Cache page renders (pickle) and OCR results (JSON) keyed by file+page hash. Track API spend per query in session state. API credentials loaded from `.env` only — never shown in UI.

**Why:** The $20 budget cap is real. Without caching, re-asking a question on the same page would re-run OCR (~2–5s) and re-render the PDF. With caching, repeated queries on the same page hit disk only. Credentials in the UI are a security risk for a tool used in a professional context.

**Tradeoff:** Cache is file-based and manual to invalidate. Must delete `cache/pages/` after changing DPI and `cache/ocr/` after changing OCR params — documented in README.

---

## Known Limitations

| Issue | Status |
|---|---|
| Dimension values on leader lines (not in table) | Partially handled — vision model reads from image; OCR remap may miss if block is fragmented |
| Tolerance superscripts (`20⁺⁰·⁰²¹`) | OCR loses superscript positioning; model gives semantically correct answer but highlight may point to base value only |
| Multi-page answers | Not supported — question is scoped to one selected page |
| `CACHE_DIR` path in `ocr.py` | Set to `../cache/ocr` — must match working directory; see README |
| Gemini `usage` field | May be `None` on some responses; guarded with `getattr` but cost shows $0.00 in that case |

---

# Version History

## [v0.1] Initial build
- `pipeline/pdf.py` — PDF → PIL images at 300 DPI, file-hash cache
- `pipeline/ocr.py` — PaddleOCR extraction, quad → axis-aligned bbox, JSON cache
- `pipeline/qa.py` — GPT-4o Vision, single page image + OCR blocks, cost tracking
- `pipeline/highlight.py` — union bbox overlay
- `app.py` — Streamlit UI with API key sidebar input
- `prompts/qa_system.txt` — initial system prompt

---

## [v0.2] PaddleOCR `show_log` removed in 2.8+
**File:** `pipeline/ocr.py`
```diff
- _ocr = PaddleOCR(use_angle_cls=True, lang="japan", show_log=False)
+ import logging
+ logging.getLogger("ppocr").setLevel(logging.ERROR)
+ _ocr = PaddleOCR(use_angle_cls=True, lang="japan")
```
**Why:** `show_log` was dropped from PaddleOCR 2.8+ API.

---

## [v0.3] PaddleOCR `cls=` kwarg removed in 2.8+
**File:** `pipeline/ocr.py`
```diff
- result = _get_ocr().ocr(arr, cls=True)
+ result = _get_ocr().ocr(arr)
```
Also added dual result-shape parser (`_parse_result`) to handle both old list-of-lists and new `RecordResult` shapes.

**Why:** `predict()` no longer accepts `cls` keyword in new API.

---

## [v0.4] PaddleOCR oneDNN crash on Windows (NotImplementedError)
**File:** `pipeline/ocr.py`
```diff
+ os.environ.setdefault("FLAGS_use_mkldnn", "0")
+ os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
```
Also changed input from numpy array to temp file path:
```diff
- result = _get_ocr().ocr(arr)
+ img.save(tmp_path, format="PNG")
+ result = _get_ocr().ocr(tmp_path)
```
**Why:** PaddlePaddle 3.x static runner hits unimplemented oneDNN op on Windows. Env flag had no effect; file-path input routes through a different code path.

---

## [v0.5] PaddlePaddle 2.6.2 unavailable on Python 3.13 → switch to EasyOCR
**File:** `pipeline/ocr.py` — full rewrite to EasyOCR
**File:** `requirements.txt`
```diff
- paddlepaddle==2.6.2
- paddleocr>=2.7.0,<2.8.0
+ easyocr>=1.7.0
```
EasyOCR init:
```python
_reader = easyocr.Reader(["ja", "en"], gpu=False, verbose=False)
```
Output parsing (same Block contract):
```python
for quad, text, _conf in _reader.readtext(arr, detail=1, paragraph=False):
    xs = [p[0] for p in quad]; ys = [p[1] for p in quad]
    blocks.append({"type":"line","text":text.strip(),
                   "bbox":[int(min(xs)),int(min(ys)),int(max(xs)),int(max(ys))]})
```
**Why:** paddlepaddle 2.6.2 wheel not published for Python 3.13. EasyOCR supports JP+EN, CPU, Python 3.13, Windows with no native backend issues.

---

## [v0.6] Highlight merging all evidence into one giant bbox
**File:** `pipeline/highlight.py`
```diff
- bbox = _union_bbox(evidence)   # single merged rectangle
- draw.rectangle([x0,y0,x1,y1], ...)
+ for block in evidence:         # one rectangle per block
+     x0,y0,x1,y1 = block["bbox"]
+     draw.rectangle([x0-PAD,y0-PAD,x1+PAD,y1+PAD], fill=FILL)
```
**Why:** union bbox spanned entire spec table. Per-block rectangles are precise.

---

## [v0.7] Ask button always disabled
**File:** `app.py`
```diff
- if st.button("Ask", type="primary", disabled=not question or not api_key):
+ if st.button("Ask", type="primary"):
+     if not question.strip():
+         st.warning("Please enter a question.")
+     elif not api_key.strip():
+         st.warning("Please enter your OpenAI API key in the sidebar.")
+     else:
+         ...
```
**Why:** `api_key` was empty by default (env var not set on Windows), keeping button permanently disabled.

---

## [v0.8] Remove API key from UI — load from .env
**File:** `app.py` — removed sidebar key input, added `load_dotenv()` at top
**File:** `requirements.txt` — added `python-dotenv>=1.0.0`
**File:** `.env.example`
```diff
- OPENAI_API_KEY=sk-...
+ URL=https://your-endpoint/v1
+ API_KEY=your-api-key
```
**Why:** API key should not be exposed in UI. Loaded from `.env` via `python-dotenv`.

---

## [v0.9] "Not found" on valid table questions — add zoomed table crop
**File:** `pipeline/qa.py` — send second image (2× zoomed bottom-40% crop) alongside full page
**File:** `pipeline/pdf.py`
```diff
- DPI = 300
+ DPI = 400
```
**File:** `prompts/qa_system.txt` — added rule to answer from zoomed image even if OCR blocks missing
**Why:** Small spec table text unreadable at full-page scale. Zoom crop + higher DPI fixes table Q&A. Delete `cache/pages/` after this change to re-render.

---

## [v0.10] Switch to custom endpoint (`URL` / `API_KEY`)
**File:** `pipeline/qa.py`
```diff
- client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
+ client = openai.OpenAI(base_url=os.environ["URL"], api_key=os.environ["API_KEY"])
```
**File:** `app.py`
```diff
- if not os.environ.get("OPENAI_API_KEY"):
+ if not os.environ.get("API_KEY"):
```
**Why:** Project uses a custom OpenAI-compatible endpoint, not the default api.openai.com.

---

## [v0.11] Evidence blocks not highlighted despite correct answer
**File:** `pipeline/qa.py` — `_remap_evidence()` upgraded with token overlap pass
```python
def _token_overlap(a, b):
    tokens_a = set(t for t in re.split(r"[\s/,]+", a.lower()) if len(t) >= 3)
    tokens_b = set(t for t in re.split(r"[\s/,]+", b.lower()) if len(t) >= 3)
    return bool(tokens_a & tokens_b)
```
Matching order in `_remap_evidence`:
1. Substring containment (exact, as before)
2. Token overlap (new — handles multi-value ratio rows)

Also added bbox deduplication via `seen: set`.
**Why:** RATIO row like `"1/80 1/100 1/120 1/160 1/200 1/240"` spans multiple OCR lines. Neither string is a substring of the other, so old matcher returned nothing. Token overlap catches shared ratio tokens like `"100"`, `"120"`.

---

## [v0.12] Highlight misses value cell — only label cell highlighted
**File:** `pipeline/qa.py`

Added `_same_row_neighbours()` and called it inside `_remap_evidence` after each match:
```python
def _same_row_neighbours(matched, blocks, row_tol=20):
    mx0, my0, mx1, my1 = matched["bbox"]
    m_cy = (my0 + my1) / 2
    neighbours = [b for b in blocks
                  if abs((b["bbox"][1]+b["bbox"][3])/2 - m_cy) <= row_tol
                  and b["bbox"][0] >= mx1]
    neighbours.sort(key=lambda b: b["bbox"][0])
    return neighbours

# inside _remap_evidence, after _add(match):
for nb in _same_row_neighbours(match, blocks):
    _add(nb)
```
**Why:** OCR splits `[減速比 RATIO]` and `[1/80 1/100 1/120 / 1/160 1/200 1/240]` into
separate blocks. Token overlap matched the label cell only. Expanding to same-row
right-side neighbours now highlights both the label and all value cells on that row.

---

## [v0.13] "Model returned no evidence blocks" — fallback search added
**File:** `pipeline/qa.py` — inside `_remap_evidence`, after the main loop

```python
if not final:
    answer_tokens = set(
        t for t in re.split(r"[\s/,\-]+", " ".join(
            str(ev.get("text","")) for ev in raw_evidence
        ).lower()) if len(t) >= 2
    )
    for b in blocks:
        b_tokens = set(t for t in re.split(r"[\s/,\-]+", b["text"].lower()) if len(t) >= 2)
        if answer_tokens & b_tokens:
            _add(b)
            for nb in _same_row_neighbours(b, blocks):
                _add(nb)
```
**Why:** When the model returns evidence text that doesn't match any OCR block
(paraphrased, merged lines, or hallucinated wording), the main loop finds nothing
and `final` stays empty. The fallback pools all evidence text into a single token
set (min length 2) and scans every OCR block for any overlap — a much wider net.
Same-row expansion still applies so value cells are included.

---

## [v0.14] Crash on empty or malformed model response
**File:** `pipeline/qa.py`
```diff
- parsed = json.loads(raw)
+ try:
+     if not raw:
+         raise ValueError("Model returned an empty response.")
+     parsed = json.loads(raw)
+ except (json.JSONDecodeError, ValueError):
+     parsed = {"answer": "Error parsing model response. Please try again.", "evidence": []}
```
**Why:** Model occasionally returns empty string or malformed JSON (e.g. on timeout
or content filter). `json.loads("")` raises an exception and crashes the app.
Fallback returns a safe dict so the UI stays alive.
Note: `st.error()` removed from this layer — `qa.py` is a pipeline module and should not import Streamlit.

---

## [v0.15] Wrong row highlighted — token overlap matches "18" across unrelated rows
**File:** `pipeline/qa.py` — `_token_overlap` and `_remap_evidence`

**Root cause (two compounding issues):**
1. `_token_overlap` min token length is 2, so short numbers like `"18"` are valid tokens.
   `"APGZ18K-2S100S1"` splits into tokens including `"18"`, which collides with `"FRAME NO. 18"`.
2. `_same_row_neighbours` then pulls in everything to the right of the wrong matched row,
   making the highlight drift further from the actual answer.

**Fix 1 — raise min token length to 4 for numeric-only tokens:**
```diff
- if len(t) >= 2
+ if len(t) >= 4 or (len(t) >= 2 and not t.isdigit())
```
Short pure-digit tokens (`"18"`, `"40"`) are now excluded from overlap matching.

**Fix 2 — label-only guard on `_same_row_neighbours`:**
```python
LABEL_HINTS = {"no", "no.", "type", "ratio", "frame", "drawing", "paint", "color",
               "lubrication", "notice", "user", "title", "scale", "unit", "date"}

def _is_label_block(block):
    tokens = block["text"].lower().split()
    return len(tokens) <= 4 and bool(set(tokens) & LABEL_HINTS)
```
```diff
- for nb in _same_row_neighbours(match, blocks):
+ if _is_label_block(match):
+     for nb in _same_row_neighbours(match, blocks):
```
**Tradeoff:** Tighter matching may occasionally miss a value cell when the label
doesn't contain a known hint word. Prefer precision over recall — a wrong highlight
is more confusing than a missing one.

---

## [v0.15b] Local file out of sync with v0.15
**File:** `pipeline/qa.py` — no code change, sync note only

The pasted local code was behind v0.15. Differences vs canonical:
- Local still had `LABEL_HINTS` and `_is_label_block` defined inline inside `_remap_evidence`
- Local was missing the `if _is_label_block(match):` guard on row expansion
- Canonical has both defined at module level and guard applied correctly

**Action:** Replace local `pipeline/qa.py` with the output file.

---

## [v0.16] External model tweaks — full audit & sync (current canonical)

### ocr.py
**GPU auto-detect**
```diff
- _reader = easyocr.Reader(["ja", "en"], gpu=False, verbose=False)
+ _reader = easyocr.Reader(["ja", "en"], gpu=torch.cuda.is_available(), verbose=False)
```
**CLAHE preprocessing added** — new `_preprocess()` function applied before readtext:
```python
def _preprocess(img_pil):
    gray = cv2.cvtColor(np.array(img_pil.convert("RGB")), cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    return clahe.apply(gray)
```
**Tuned readtext params:**
```diff
- raw = _get_reader().readtext(arr, detail=1, paragraph=False)
+ raw = _get_reader().readtext(arr, detail=1, paragraph=False,
+     text_threshold=0.5, low_text=0.3, link_threshold=0.3,
+     canvas_size=2560, mag_ratio=1.5)
```
**Cache path fix:**
```diff
- CACHE_DIR = Path("cache/ocr")
+ CACHE_DIR = Path("../cache/ocr")
```
**New deps:** `opencv-python`, `torch` added to requirements.txt

### qa.py
**Model switched:**
```diff
- MODEL = "gpt-4o"
+ MODEL = "gemini-3-flash"
```
**`_remap_evidence` fully rewritten** — new signature `(raw_evidence, blocks, img_height)`:
- Scoped to `table_blocks` (bottom 55% of image) as primary search space
- Pass 1: strict substring — searches ALL blocks, expands full row if table block
- Pass 2: best-score token match (threshold ≥ 2 tokens) — table-focused
- Pass 3: neighbour merge for split OCR tokens (e.g. `"4-"` + `"ø11"`)
- `img_height` passed in so table region is image-relative, not hardcoded

**`usage` guard for models that don't return usage:**
```diff
- usage = response.usage
+ usage = getattr(response, "usage", None)
+ cost = 0.0
+ if usage:
+     cost = (...)
```
**`load_dotenv()` moved into qa.py** (belt-and-suspenders alongside app.py).

### app.py
**`MODEL` imported and shown in spinner:**
```diff
- from pipeline.qa import ask
+ from pipeline.qa import ask, MODEL
- with st.spinner("Asking GPT-4o…"):
+ with st.spinner(f"Asking {MODEL}"):
```
