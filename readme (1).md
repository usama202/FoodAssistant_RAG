# Pakistan Food Composition Table – RAG Assistant

Ask any question about the *Food Composition Table for Pakistan* and get answers grounded only in the table (with page citations).

**Stack:** FastAPI · FAISS (in-memory) · fastembed `BAAI/bge-small-en-v1.5` (ONNX, CPU, no PyTorch) · Groq LLM (`llama-3.3-70b-versatile`) · single-page chat UI.

**Scanned PDFs.** The FAO book is a scan (no text layer), so the app automatically runs OCR (`rapidocr`, ONNX, CPU only, no downloads) page by page, groups the words into table lines, and keeps each page's column headings with its rows. OCR takes roughly 3–6 s per page, so the first build of the 73-page book can take **5–10 minutes** on Render's free CPU. The header shows `OCR page N/73`; the chat answers once it says `ready`. OCR results are cached in `ocr_cache_*.json` next to the PDF (or in `data/`), so a restart on the same disk is fast.

**How it works.** On every startup the app finds the PDF, parses each table row into one chunk (`Group: CEREALS. Food name: … | Energy (kcal): … | Iron (mg): …`, with headers carried across pages), embeds all chunks and builds a FAISS index. The web server starts immediately; `/health` and the UI header show build progress. A question is embedded, the top matches are retrieved (vector score + light keyword re-rank), and Groq answers from those rows only.

Files: `app.py`, `requirements.txt`, `readme.md` (plus the PDF, see step 1).

---

## Step 0 – Get a free Groq API key
Create one at <https://console.groq.com/keys>. Keep it secret – never commit it to GitHub.

## Step 1 – Code → GitHub (via the web UI)
1. Download the PDF from  
   <https://www.fao.org/fileadmin/templates/food_composition/documents/regional/Book_Food_Composition_Table_for_Pakistan_.pdf>
2. On GitHub: **New repository** (e.g. `pfct-rag`) → **Add file → Upload files**.
3. Drag in `app.py`, `requirements.txt`, `readme.md` **and the PDF** (browser uploads are limited to 25 MB per file) → **Commit changes**.

The app uses any `*.pdf` sitting next to `app.py`. If none is found it tries to download the FAO link above at startup (set `PDF_URL` to change it). Committing the PDF is the reliable option, because FAO may block cloud servers.

## Step 2 – Deploy on Render (free)
1. <https://dashboard.render.com> → **New + → Web Service** → connect your GitHub repo.
2. Settings:
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python app.py`
   - **Instance Type:** Free
3. **Environment variables:**
   | Key | Value |
   |---|---|
   | `GROQ_API_KEY` | your key |
   | `GROQ_MODEL` | optional, default `llama-3.3-70b-versatile` (use `llama-3.1-8b-instant` for higher free limits) |
4. **Create Web Service.** After the build, open the URL. The header shows `building…` for a minute or two while embeddings are created, then `ready (N chunks)`.

Free-tier notes: the service sleeps after ~15 min idle, and its disk is wiped on every redeploy and wake-up, so OCR + embedding re-run each time. To skip OCR for good, run the app once on Colab (below), download the generated `ocr_cache_*.json` and upload it to the repo next to the PDF; the app reuses it automatically (use the default `OCR_SCALE` on both). Keep the service awake by opening it before you need it. The 512 MB RAM limit is enough; the embedding model (~130 MB) downloads on first start.

## Run on Google Colab (free)
Upload the three files and the PDF to the Colab file panel (or `git clone` your repo), then run:

```python
!pip install -q -r requirements.txt

import os, subprocess, time
from google.colab import userdata, output          # store GROQ_API_KEY under the 🔑 Secrets tab
os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")

subprocess.Popen(["python", "app.py"])             # PORT defaults to 8000
time.sleep(8)
output.serve_kernel_port_as_iframe(8000, height=700)
```

Check progress with `!curl -s localhost:8000/health`. Embedding runs on CPU, so no GPU is needed.

## Run locally
```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key
python app.py        # http://localhost:8000
```

## API
`POST /api/chat` with `{"message": "iron in spinach?", "history": [{"role":"user","content":"..."}]}`
returns `{"answer": "...", "sources": [{"page": 45, "text": "...", "score": 0.83}]}`. `GET /health` shows index status.

## Configuration (env vars)
`GROQ_API_KEY` (required) · `GROQ_MODEL` · `EMBED_MODEL` · `PDF_PATH` · `PDF_URL` · `TOP_K` (default 8) · `MAX_CHUNK_CHARS` · `OCR_SCALE` (default 2.0) · `PORT`

## Limits and troubleshooting
- **Ranking questions** ("top 10 foods highest in iron") are answered from the top retrieved rows only, so they can miss foods. Raise `TOP_K` (mind Groq's free-tier tokens-per-minute cap).
- **Slow first start**: that is OCR on a scanned PDF (see above). Lower `OCR_SCALE` (e.g. `1.5`) to speed it up at some cost in accuracy.
- **Misread numbers**: OCR can confuse digits on poor scans; check the cited rows under *Sources* and the printed table for anything critical.
- **Odd column labels** in answers: the PDF's header layout was parsed imperfectly; check the cited chunks under *Sources* in the UI.
- **Groq 429 errors**: free-tier rate limit; wait a few seconds or use `llama-3.1-8b-instant`.
