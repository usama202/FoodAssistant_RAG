# Pakistan Food Composition Table – RAG Assistant

Ask any question about the *Food Composition Table for Pakistan* and get answers grounded only in the table (with page citations).

**Stack:** FastAPI · FAISS (in-memory) · fastembed `BAAI/bge-small-en-v1.5` (ONNX, CPU, no PyTorch) · Groq LLM (`llama-3.3-70b-versatile`) · single-page chat UI.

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
   | `PYTHON_VERSION` | `3.11.9` |
   | `GROQ_MODEL` | optional, default `llama-3.3-70b-versatile` (use `llama-3.1-8b-instant` for higher free limits) |
4. **Create Web Service.** After the build, open the URL. The header shows `building…` for a minute or two while embeddings are created, then `ready (N chunks)`.

Free-tier notes: the service sleeps after ~15 min idle and the index is rebuilt on wake-up (the first load is slow). The 512 MB RAM limit is enough; the embedding model (~130 MB) downloads on first start.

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
`GROQ_API_KEY` (required) · `GROQ_MODEL` · `EMBED_MODEL` · `PDF_PATH` · `PDF_URL` · `TOP_K` (default 8) · `MAX_CHUNK_CHARS` · `PORT`

## Limits and troubleshooting
- **Ranking questions** ("top 10 foods highest in iron") are answered from the top retrieved rows only, so they can miss foods. Raise `TOP_K` (mind Groq's free-tier tokens-per-minute cap).
- **Status `error: …no extractable text`**: the PDF is scanned images. Use a text-based copy or OCR it first.
- **Odd column labels** in answers: the PDF's header layout was parsed imperfectly; check the cited chunks under *Sources* in the UI.
- **Groq 429 errors**: free-tier rate limit; wait a few seconds or use `llama-3.1-8b-instant`.
