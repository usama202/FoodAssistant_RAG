"""
Pakistan Food Composition Table - RAG chat app
Stack : FastAPI + FAISS + fastembed (ONNX, CPU) + Groq (LLM)
Runs  : locally, on Google Colab (free) and on Render (free web service)

On startup the app:
  1. finds the PDF (a *.pdf next to this file, PDF_PATH, or downloads PDF_URL),
  2. parses tables row-by-row (headers are carried across pages),
  3. embeds every chunk and builds an in-memory FAISS index,
and then serves a chat UI at "/" and an API at POST /api/chat.
"""
import gc
import hashlib
import json
import logging
import os
import re
import threading
import urllib.request
from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np
import pdfplumber
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastembed import TextEmbedding
from groq import Groq
from pydantic import BaseModel

# --------------------------------------------------------------------------- #
# Configuration (all overridable with environment variables)
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")  # ~130 MB, 384-dim
PDF_PATH = os.getenv("PDF_PATH", "")  # optional explicit path
PDF_URL = os.getenv(
    "PDF_URL",
    "https://www.fao.org/fileadmin/templates/food_composition/documents/regional/"
    "Book_Food_Composition_Table_for_Pakistan_.pdf",
)
TOP_K = int(os.getenv("TOP_K", "8"))
MAX_CHUNK_CHARS = int(os.getenv("MAX_CHUNK_CHARS", "900"))
TEXT_CHUNK_CHARS = int(os.getenv("TEXT_CHUNK_CHARS", "900"))
TEXT_CHUNK_OVERLAP = int(os.getenv("TEXT_CHUNK_OVERLAP", "150"))
PORT = int(os.getenv("PORT", "8000"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pfct-rag")

# --------------------------------------------------------------------------- #
# PDF discovery
# --------------------------------------------------------------------------- #
def find_pdfs() -> List[Path]:
    """Local PDFs win; otherwise try to download PDF_URL once."""
    if PDF_PATH and Path(PDF_PATH).is_file():
        return [Path(PDF_PATH)]
    found = sorted(set(BASE_DIR.glob("*.pdf")) | set((BASE_DIR / "data").glob("*.pdf")))
    if found:
        return found
    if PDF_URL:
        dest = BASE_DIR / "data" / "pakistan_food_composition_table.pdf"
        dest.parent.mkdir(exist_ok=True)
        log.info("No local PDF found, downloading %s", PDF_URL)
        req = urllib.request.Request(PDF_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
            f.write(r.read())
        return [dest]
    return []


# --------------------------------------------------------------------------- #
# PDF -> chunks
# --------------------------------------------------------------------------- #
NUM_RE = re.compile(r"^[<>~±]?\s*-?\d+([.,]\d+)?\s*[a-zA-Z%]{0,3}$")
EMPTY_MARKS = {"", "-", "–", "—", "nan", "none", "n/a", "na", "tr*"}


def clean(cell) -> str:
    if cell is None:
        return ""
    return re.sub(r"\s+", " ", str(cell)).strip()


def is_numeric(s: str) -> bool:
    s = s.strip()
    return bool(NUM_RE.match(s)) or s.lower() in {"tr", "trace"}


def looks_like_header(row: List[str]) -> bool:
    cells = [c for c in row if c]
    if len(cells) < 3:
        return False
    numeric = sum(is_numeric(c) for c in cells)
    return numeric / len(cells) < 0.25


def forward_fill(row: List[str]) -> List[str]:
    out, last = [], ""
    for c in row:
        last = c or last
        out.append(last)
    return out


def merge_headers(top: List[str], bottom: List[str]) -> List[str]:
    top = forward_fill(top)
    merged = []
    for t, b in zip(top, bottom):
        if b and t and b.lower() != t.lower():
            merged.append(f"{t} {b}")
        else:
            merged.append(b or t)
    return merged


def row_to_chunk(page_no: int, group: str, header: List[str], row: List[str]) -> Optional[str]:
    pairs = []
    for i, val in enumerate(row):
        if val.lower() in EMPTY_MARKS:
            continue
        label = header[i] if i < len(header) and header[i] else f"column {i + 1}"
        pairs.append(f"{label}: {val}")
    if len(pairs) < 2:
        return None
    prefix = f"[Pakistan Food Composition Table, page {page_no}]"
    if group:
        prefix += f" Group: {group}."
    return (prefix + " " + " | ".join(pairs))[:MAX_CHUNK_CHARS]


def split_text(text: str, page_no: int) -> List[dict]:
    text = re.sub(r"[ \t]+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        piece = text[start:start + TEXT_CHUNK_CHARS].strip()
        if len(piece) > 40:
            chunks.append({"text": f"[Pakistan Food Composition Table, page {page_no}] {piece}",
                           "page": page_no})
        if start + TEXT_CHUNK_CHARS >= len(text):
            break
        start += TEXT_CHUNK_CHARS - TEXT_CHUNK_OVERLAP
    return chunks


def pdf_to_chunks(path: Path, progress=None) -> List[dict]:
    chunks: List[dict] = []
    header: List[str] = []
    prev_was_header = False
    group = ""
    pages_with_text = 0

    with pdfplumber.open(str(path)) as pdf:
        total = len(pdf.pages)
        for pno, page in enumerate(pdf.pages, start=1):
            try:
                tables = page.extract_tables()
                if not tables:  # borderless tables: try text-alignment strategy
                    tables = page.extract_tables({"vertical_strategy": "text",
                                                  "horizontal_strategy": "text"}) or []
                    tables = [t for t in tables if t and len(t) >= 4 and len(t[0]) >= 4]
                page_text = page.extract_text() or ""
            except Exception as e:  # keep going on bad pages
                log.warning("page %s failed: %s", pno, e)
                page.flush_cache()
                continue
            if page_text.strip():
                pages_with_text += 1

            made = 0
            for table in tables:
                for raw in table:
                    row = [clean(c) for c in raw]
                    if not any(row):
                        continue
                    nonempty = [c for c in row if c]
                    # a lone cell = food-group / section title
                    if len(nonempty) == 1 and not is_numeric(nonempty[0]) and len(nonempty[0]) < 120:
                        group = nonempty[0]
                        prev_was_header = False
                        continue
                    if looks_like_header(row):
                        if prev_was_header and header:
                            n = max(len(header), len(row))
                            header = merge_headers(header + [""] * (n - len(header)),
                                                   row + [""] * (n - len(row)))
                        else:
                            header = row
                        prev_was_header = True
                        continue
                    prev_was_header = False
                    text = row_to_chunk(pno, group, header, row)
                    if text:
                        chunks.append({"text": text, "page": pno})
                        made += 1

            # pages without usable tables (intro, notes, annexes): index plain text
            if made < 3 and page_text.strip():
                chunks.extend(split_text(page_text, pno))
            page.flush_cache()

    log.info("%s: %d pages, %d with text, %d chunks", path.name, total, pages_with_text, len(chunks))
    if pages_with_text < max(1, total * 0.2):  # scanned book -> no text layer -> OCR it
        log.info("PDF has no usable text layer; switching to OCR")
        return ocr_chunks(path, progress)
    return chunks


# --------------------------------------------------------------------------- #
# OCR path for scanned PDFs (rapidocr = ONNX, CPU only, models ship in the wheel)
# --------------------------------------------------------------------------- #
OCR_SCALE = float(os.getenv("OCR_SCALE", "2.0"))  # 2.0 ~ 144 dpi; lower = faster
ROWS_PER_CHUNK, ROW_STEP = 4, 3


def ocr_pages(path: Path, progress=None) -> List[List[str]]:
    """Return, for every page, the list of text lines (cells joined by ' | '). Cached on disk."""
    digest = hashlib.sha1(path.read_bytes()).hexdigest()[:10]
    cache_dirs = [BASE_DIR, BASE_DIR / "data"]
    for d in cache_dirs:
        f = d / f"ocr_cache_{digest}_{OCR_SCALE}.json"
        if f.is_file():
            log.info("Using OCR cache %s", f)
            return json.loads(f.read_text())

    import pypdfium2 as pdfium
    from rapidocr import RapidOCR

    engine = RapidOCR()
    pdf = pdfium.PdfDocument(str(path))
    pages: List[List[str]] = []
    for i in range(len(pdf)):
        if progress:
            progress(f"OCR page {i + 1}/{len(pdf)} (scanned PDF, one-off per start)")
        page = pdf[i]
        img = np.array(page.render(scale=OCR_SCALE).to_pil().convert("RGB"))
        page.close()
        res = engine(img)
        boxes = getattr(res, "boxes", None)
        txts = getattr(res, "txts", None)
        items = []
        if boxes is not None and txts is not None:
            for b, t in zip(boxes, txts):
                b = np.asarray(b)
                items.append((float(b[:, 1].mean()), float(b[:, 0].min()),
                              float(b[:, 1].max() - b[:, 1].min()), clean(t)))
        pages.append(items_to_lines(items))
        del img, res
    del engine
    gc.collect()
    for d in cache_dirs:  # best effort; read-only/ephemeral disks are fine
        try:
            d.mkdir(exist_ok=True)
            (d / f"ocr_cache_{digest}_{OCR_SCALE}.json").write_text(json.dumps(pages))
            break
        except Exception:
            continue
    return pages


def items_to_lines(items) -> List[str]:
    """Group OCR boxes into visual lines by y position, order cells left to right."""
    if not items:
        return []
    items = sorted(items)
    heights = sorted(h for _, _, h, _ in items)
    tol = max(6.0, 0.6 * heights[len(heights) // 2])
    lines, cur, cur_y = [], [], None
    for y, x, _, t in items:
        if cur and abs(y - cur_y) > tol:
            lines.append(cur)
            cur = []
        cur.append((x, t))
        cur_y = y if len(cur) == 1 else (cur_y * (len(cur) - 1) + y) / len(cur)
    if cur:
        lines.append(cur)
    return [" | ".join(t for _, t in sorted(l)) for l in lines if any(t for _, t in l)]


def numeric_density(line: str) -> float:
    cells = [c.strip() for c in line.split("|") if c.strip()]
    return sum(is_numeric(c) for c in cells) / len(cells) if cells else 0.0


def ocr_chunks(path: Path, progress=None) -> List[dict]:
    pages = ocr_pages(path, progress)
    chunks: List[dict] = []
    last_header = ""
    for pno, lines in enumerate(pages, start=1):
        if not lines:
            continue
        first_data = next((i for i, l in enumerate(lines) if numeric_density(l) >= 0.4
                           and sum(is_numeric(c.strip()) for c in l.split("|")) >= 3), None)
        if first_data is None or first_data > 10:  # prose / contents / notes page
            chunks.extend(split_text("\n".join(lines), pno))
            continue
        if first_data >= 2:  # a fresh column-heading block at the top of the page
            last_header = " / ".join(lines[:first_data])[:400]
        data = lines[first_data:] if first_data >= 2 else lines
        head = f" Column headings: {last_header}." if last_header else ""
        for s0 in range(0, len(data), ROW_STEP):
            rows = data[s0:s0 + ROWS_PER_CHUNK]
            text = (f"[Pakistan Food Composition Table, page {pno}]{head} Rows (cells separated by |): "
                    + " // ".join(rows))
            chunks.append({"text": text[:MAX_CHUNK_CHARS + 400], "page": pno})
    log.info("OCR produced %d chunks from %d pages", len(chunks), len(pages))
    if not chunks:
        raise RuntimeError("OCR found no text in the PDF.")
    return chunks


# --------------------------------------------------------------------------- #
# Vector store (FAISS, built in memory on startup)
# --------------------------------------------------------------------------- #
STOP = set("""a an the of in on for to is are was were what which who how much many does do
with and or from by at as be it its this that these those me my tell give show list per
100 g gram grams content contain contains amount value values food foods composition""".split())


def tokens(s: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in STOP and len(t) > 1}


class Store:
    def __init__(self):
        self.status = "starting"
        self.message = "Starting up"
        self.chunks: List[dict] = []
        self.tokens: List[set] = []
        self.index = None
        self.embedder = None
        self.lock = threading.Lock()

    def build(self):
        try:
            self.status, self.message = "building", "Locating PDF"
            pdfs = find_pdfs()
            if not pdfs:
                raise RuntimeError("No PDF found. Put the Pakistan Food Composition Table PDF "
                                   "next to app.py or set PDF_URL.")
            chunks: List[dict] = []
            for p in pdfs:
                self.message = f"Parsing {p.name}"
                chunks.extend(pdf_to_chunks(p, lambda m: setattr(self, 'message', m)))
            if not chunks:
                raise RuntimeError("No text chunks could be extracted from the PDF.")

            gc.collect()
            self.message = f"Loading embedding model ({EMBED_MODEL})"
            self.embedder = TextEmbedding(model_name=EMBED_MODEL)

            self.message = f"Embedding {len(chunks)} chunks"
            vecs = np.array(list(self.embedder.embed([c["text"] for c in chunks], batch_size=64)),
                            dtype="float32")
            faiss.normalize_L2(vecs)
            index = faiss.IndexFlatIP(vecs.shape[1])
            index.add(vecs)

            with self.lock:
                self.chunks, self.index = chunks, index
                self.tokens = [tokens(c["text"]) for c in chunks]
            self.status, self.message = "ready", f"{len(chunks)} chunks indexed"
            log.info("Index ready: %d chunks", len(chunks))
        except Exception as e:  # surface the reason in /health and the UI
            log.exception("Index build failed")
            self.status, self.message = "error", str(e)

    def search(self, query: str, k: int = TOP_K) -> List[dict]:
        q = np.array(list(self.embedder.query_embed([query])), dtype="float32")
        faiss.normalize_L2(q)
        n = min(len(self.chunks), k * 4)
        sims, ids = self.index.search(q, n)
        qt = tokens(query)
        scored = []
        for sim, i in zip(sims[0], ids[0]):
            if i < 0:
                continue
            overlap = len(qt & self.tokens[i]) / len(qt) if qt else 0.0
            scored.append((float(sim) + 0.25 * overlap, int(i)))  # light hybrid re-rank
        scored.sort(reverse=True)
        return [{**self.chunks[i], "score": round(s, 3)} for s, i in scored[:k]]


store = Store()

# --------------------------------------------------------------------------- #
# LLM
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """You are a nutrition assistant for the Food Composition Table for Pakistan.
Answer ONLY from the CONTEXT excerpts provided with each question. Rules:
- Quote nutrient values exactly as in the context and keep the units/column names from the table
  (values are normally per 100 g edible portion - say so only if the context says so).
- Cite pages like (p. 45). When comparing foods, use a short markdown table.
- If the context lacks the answer, say you could not find it in the table. Do not guess or use
  outside knowledge for numbers. If the context only partly answers (e.g. ranking across ALL
  foods), give what the retrieved rows show and say the list may be incomplete.
- Do simple arithmetic (scaling to a portion, sums, differences) when asked and show the working.
- Be concise. You are not a doctor; for medical diets suggest consulting a professional."""

_groq: Optional[Groq] = None


def groq_client() -> Groq:
    global _groq
    if _groq is None:
        _groq = Groq(api_key=GROQ_API_KEY)
    return _groq


class Turn(BaseModel):
    role: str
    content: str


class ChatIn(BaseModel):
    message: str
    history: List[Turn] = []


def answer(message: str, history: List[Turn]) -> dict:
    # short follow-ups ("and its iron?") borrow the previous user question for retrieval
    query = message
    if len(message.split()) < 6:
        prev = [t.content for t in history if t.role == "user"]
        if prev:
            query = prev[-1] + " " + message
    hits = store.search(query)
    context = "\n\n".join(f"[{i + 1}] {h['text']}" for i, h in enumerate(hits))
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    msgs += [{"role": t.role, "content": t.content[:1500]}
             for t in history[-6:] if t.role in ("user", "assistant")]
    msgs.append({"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {message}"})
    resp = groq_client().chat.completions.create(
        model=GROQ_MODEL, messages=msgs, temperature=0.1, max_tokens=900)
    return {"answer": resp.choices[0].message.content,
            "sources": [{"page": h["page"], "text": h["text"], "score": h["score"]} for h in hits]}


# --------------------------------------------------------------------------- #
# Web app
# --------------------------------------------------------------------------- #
app = FastAPI(title="Pakistan Food Composition RAG")


@app.on_event("startup")
def _startup():
    # build in the background so the port opens immediately (Render health check)
    threading.Thread(target=store.build, daemon=True).start()


@app.get("/health")
def health():
    return {"status": store.status, "message": store.message,
            "chunks": len(store.chunks), "groq_key_set": bool(GROQ_API_KEY)}


@app.post("/api/chat")
def chat(body: ChatIn):
    if store.status != "ready":
        return JSONResponse({"error": f"Index not ready ({store.status}): {store.message}"}, 503)
    if not GROQ_API_KEY:
        return JSONResponse({"error": "GROQ_API_KEY is not set on the server."}, 500)
    if not body.message.strip():
        return JSONResponse({"error": "Empty question."}, 400)
    try:
        return answer(body.message.strip(), body.history)
    except Exception as e:
        log.exception("chat failed")
        msg = str(e)
        if "rate" in msg.lower() or "429" in msg:
            msg = "Groq rate limit reached on the free tier. Wait a few seconds and retry."
        return JSONResponse({"error": msg}, 502)


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pakistan Food Composition Assistant</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/marked/12.0.2/marked.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/dompurify/3.1.6/purify.min.js"></script>
<style>
:root{--bg:#f6f7f4;--card:#fff;--ink:#1d2a1f;--mut:#667;--acc:#1f7a4d;--bd:#dde3da;--me:#e4f2e9}
@media(prefers-color-scheme:dark){:root{--bg:#121613;--card:#1a201b;--ink:#e6ece7;--mut:#9aa89d;--acc:#4cc38a;--bd:#2c372e;--me:#20372a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif;display:flex;flex-direction:column;height:100dvh}
header{padding:14px 16px;border-bottom:1px solid var(--bd);background:var(--card)}
header h1{margin:0;font-size:1.05rem}header small{color:var(--mut)}
#st{font-size:.8rem;color:var(--mut)}
#log{flex:1;overflow:auto;padding:16px;max-width:860px;width:100%;margin:0 auto}
.m{padding:10px 14px;border-radius:12px;margin:10px 0;border:1px solid var(--bd);background:var(--card);overflow-x:auto}
.m.u{background:var(--me);margin-left:15%}
.m table{border-collapse:collapse;font-size:.9rem}.m th,.m td{border:1px solid var(--bd);padding:4px 8px}
details{margin-top:8px;font-size:.82rem;color:var(--mut)}details p{margin:6px 0;border-left:3px solid var(--bd);padding-left:8px}
form{display:flex;gap:8px;padding:12px 16px;border-top:1px solid var(--bd);background:var(--card);max-width:100%}
form div{display:flex;gap:8px;max-width:860px;width:100%;margin:0 auto}
input{flex:1;padding:11px 12px;border-radius:10px;border:1px solid var(--bd);background:var(--bg);color:var(--ink);font:inherit}
button{padding:0 18px;border:0;border-radius:10px;background:var(--acc);color:#fff;font:inherit;cursor:pointer}
button:disabled{opacity:.5}.ex{color:var(--acc);cursor:pointer;text-decoration:underline;display:block;margin:4px 0}
</style></head><body>
<header><h1>Pakistan Food Composition Assistant</h1><small>Answers come only from the Food Composition Table for Pakistan.</small> <span id="st"></span></header>
<div id="log"><div class="m">Ask about calories, protein, iron, vitamins, minerals and more for Pakistani foods. Try:
<span class="ex">How much iron is in 100 g of spinach?</span>
<span class="ex">Compare the protein and energy of lentils (masoor) and chickpeas.</span>
<span class="ex">Which foods in the table are rich in vitamin A?</span></div></div>
<form id="f"><div><input id="q" placeholder="Ask a question about the table..." autocomplete="off"><button id="b">Send</button></div></form>
<script>
const log=document.getElementById('log'),q=document.getElementById('q'),b=document.getElementById('b'),st=document.getElementById('st');
let history=[];
const md=t=>DOMPurify.sanitize(marked.parse(t));
function add(cls,html){const d=document.createElement('div');d.className='m '+cls;d.innerHTML=html;log.appendChild(d);log.scrollTop=log.scrollHeight;return d}
async function poll(){try{const h=await (await fetch('/health')).json();
 st.textContent=h.status==='ready'?'· ready ('+h.chunks+' chunks)':'· '+h.status+': '+h.message;
 if(h.status==='building'||h.status==='starting')setTimeout(poll,3000)}catch(e){setTimeout(poll,5000)}}
poll();
document.querySelectorAll('.ex').forEach(e=>e.onclick=()=>{q.value=e.textContent;q.focus()});
document.getElementById('f').onsubmit=async ev=>{ev.preventDefault();const m=q.value.trim();if(!m)return;
 q.value='';b.disabled=true;add('u',DOMPurify.sanitize(m));const w=add('','Thinking…');
 try{const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:m,history:history.slice(-6)})});
  const j=await r.json();if(!r.ok)throw new Error(j.error||r.statusText);
  w.innerHTML=md(j.answer)+'<details><summary>Sources ('+j.sources.length+')</summary>'+j.sources.map(s=>'<p><b>p.'+s.page+'</b> '+DOMPurify.sanitize(s.text.slice(0,300))+'…</p>').join('')+'</details>';
  history.push({role:'user',content:m},{role:'assistant',content:j.answer});
 }catch(e){w.textContent='Error: '+e.message}
 b.disabled=false;q.focus()};
</script></body></html>"""


@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
def home():
    return PAGE


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")
