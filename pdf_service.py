from sentence_transformers import SentenceTransformer

model = SentenceTransformer("google/embeddinggemma-300m")

import re
import sys
import json
import numpy as np
from pathlib import Path
from pypdf import PdfReader
import pdfplumber
from sentence_transformers import SentenceTransformer
    

# ── Helpers ───────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Basic text normalisation."""
    text = re.sub(r'\n{3,}', '\n\n', text)        # collapse excessive blank lines
    text = re.sub(r'[ \t]+', ' ', text)            # collapse whitespace
    text = re.sub(r'-\n([a-z])', r'\1', text)      # re-join hyphenated line-breaks
    text = text.strip()
    return text


# ── Core extraction ───────────────────────────────────────────────────────────

def extract_metadata(pdf_path: str) -> dict:
    """Return document metadata using pypdf."""
    reader = PdfReader(pdf_path)
    meta = reader.metadata or {}
    return {
        "title":    meta.get("/Title", ""),
        "author":   meta.get("/Author", ""),
        "subject":  meta.get("/Subject", ""),
        "creator":  meta.get("/Creator", ""),
        "pages":    len(reader.pages),
    }


def extract_text_digital(pdf_path: str) -> dict:
    """
    Extract text from a digital (text-layer) PDF using pdfplumber.
    Returns a dict with per-page text and combined text.
    """
    
    pages_text = {}
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            raw = page.extract_text() or ""
            pages_text[i] = clean_text(raw)

    combined = "\n\n".join(
        f"--- Page {p} ---\n{t}" for p, t in pages_text.items() if t
    )
    return {"pages": pages_text, "combined": combined}


def extract_tables(pdf_path: str) -> list[list]:
    """Extract all tables from a PDF as a flat list of (page, table) tuples."""
    import pdfplumber

    results = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            tables = page.extract_tables()
            for table in tables:
                results.append({"page": i, "table": table})
    return results


def extract_text_ocr(pdf_path: str, lang: str = "eng") -> dict:
    """
    Extract text from a scanned PDF using OCR.
    Requires: pytesseract, pdf2image, and Tesseract + Poppler installed.
    """
    import pytesseract
    from pdf2image import convert_from_path

    images = convert_from_path(pdf_path, dpi=300)
    pages_text = {}
    for i, image in enumerate(images, start=1):
        raw = pytesseract.image_to_string(image, lang=lang)
        pages_text[i] = clean_text(raw)

    combined = "\n\n".join(
        f"--- Page {p} ---\n{t}" for p, t in pages_text.items() if t
    )
    return {"pages": pages_text, "combined": combined}


# ── Auto-detect & main interface ──────────────────────────────────────────────

def is_scanned_pdf(pdf_path: str, sample_pages: int = 3) -> bool:
    """
    Heuristic: if the first few pages yield very little extractable text,
    assume the PDF is scanned/image-based.
    """
    import pdfplumber

    with pdfplumber.open(pdf_path) as pdf:
        total_chars = 0
        for page in pdf.pages[:sample_pages]:
            total_chars += len(page.extract_text() or "")
    # Fewer than 50 chars per sampled page → likely scanned
    return total_chars < 50 * sample_pages


def preprocess_pdf(
    pdf_path: str,
    force_ocr: bool = False,
    ocr_lang: str = "eng",
    extract_tables_flag: bool = True,
    save_output: bool = True,
) -> dict:
    """
    Full pipeline:
      1. Detect PDF type (digital vs scanned)
      2. Extract text (pdfplumber or OCR)
      3. Optionally extract tables
      4. Collect metadata
      5. Optionally save results to .txt file

    Args:
        pdf_path:            Path to the input PDF.
        force_ocr:           Always use OCR even if text layer exists.
        ocr_lang:            Tesseract language code (default "eng").
        extract_tables_flag: Also extract tables.
        save_output:         Write extracted text to <pdf_name>_extracted.txt.

    Returns:
        A dict with keys: metadata, text (per-page + combined), tables (optional).
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    print(f"[*] Processing: {path.name}")

    # 1. Metadata
    print("[*] Extracting metadata …")
    metadata = extract_metadata(pdf_path)
    print(f"    Title : {metadata['title'] or '(none)'}")
    print(f"    Author: {metadata['author'] or '(none)'}")
    print(f"    Pages : {metadata['pages']}")

    # 2. Text
    scanned = force_ocr or is_scanned_pdf(pdf_path)
    if scanned:
        print("[*] Detected scanned/image PDF — using OCR …")
        text_data = extract_text_ocr(pdf_path, lang=ocr_lang)
    else:
        print("[*] Detected digital PDF — extracting text layer …")
        text_data = extract_text_digital(pdf_path)

    print(f"    Extracted {len(text_data['combined'])} characters across "
          f"{len(text_data['pages'])} pages.")

    # 3. Tables
    tables = []
    if extract_tables_flag and not scanned:
        print("[*] Extracting tables …")
        tables = extract_tables(pdf_path)
        print(f"    Found {len(tables)} table(s).")

    # 4. Save
    if save_output:
        out_path = path.with_name(path.stem + "_extracted.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"=== Metadata ===\n")
            for k, v in metadata.items():
                f.write(f"{k}: {v}\n")
            f.write("\n=== Extracted Text ===\n\n")
            f.write(text_data["combined"])
            if tables:
                f.write("\n\n=== Tables ===\n\n")
                for entry in tables:
                    f.write(f"--- Table on page {entry['page']} ---\n")
                    for row in entry["table"]:
                        f.write("\t".join(str(c or "") for c in row) + "\n")
                    f.write("\n")
        print(f"[✓] Output saved → {out_path}")

    return {
        "metadata": metadata,
        "text":     text_data,
        "tables":   tables,
    }


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
    split_on_sentences: bool = True,
) -> list[str]:
    """
    Split text into overlapping chunks suitable for embedding.

    Args:
        text:                 The cleaned input text.
        chunk_size:           Max number of characters per chunk.
        overlap:              Number of characters to overlap between chunks.
        split_on_sentences:   Try to break on sentence boundaries first.

    Returns:
        List of text chunk strings.
    """
    if not text.strip():
        return []

    if split_on_sentences:
        # Split on sentence-ending punctuation
        sentences = re.split(r'(?<=[.!?])\s+', text)
    else:
        sentences = [text]

    chunks = []
    current = ""

    for sentence in sentences:
        # If adding this sentence would exceed chunk_size, flush
        if len(current) + len(sentence) + 1 > chunk_size and current:
            chunks.append(current.strip())
            # Start new chunk with overlap from end of previous chunk
            current = current[-overlap:] + " " + sentence if overlap > 0 else sentence
        else:
            current = (current + " " + sentence).strip()

    if current.strip():
        chunks.append(current.strip())

    # Safety: split any chunk that is still oversized (e.g. no sentence breaks)
    final_chunks = []
    for chunk in chunks:
        if len(chunk) <= chunk_size:
            final_chunks.append(chunk)
        else:
            for start in range(0, len(chunk), chunk_size - overlap):
                final_chunks.append(chunk[start : start + chunk_size])

    return [c for c in final_chunks if c.strip()]


# ── Embedding ─────────────────────────────────────────────────────────────────

# Gemma embedding model hosted on Hugging Face
GEMMA_EMBEDDING_MODEL = "google/embeddinggemma-300m"   # swap for your preferred variant
# Lightweight alternative that is publicly available without gating:
GEMMA_EMBEDDING_MODEL_ALT = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model(model_name: str = GEMMA_EMBEDDING_MODEL):
    """
    Load a SentenceTransformer model.

    Gemma embedding models are gated on HuggingFace — you need to:
      1. Accept the licence at https://huggingface.co/google/gemma-3n-E4B-it
      2. Run `huggingface-cli login` (or set HF_TOKEN env var)

    If you don't have access yet, pass model_name=GEMMA_EMBEDDING_MODEL_ALT
    to use a freely available fallback.
    """
    print(f"[*] Loading embedding model: {model_name} …")
    model = SentenceTransformer(model_name)
    print(f"    Embedding dimension: {model.get_sentence_embedding_dimension()}")
    return model


def embed_chunks(
    chunks: list[str],
    model,
    batch_size: int = 32,
    normalize: bool = True,
    task_instruction: str | None = "Represent this text for retrieval:",
) -> np.ndarray:
    """
    Generate embeddings for a list of text chunks.

    Args:
        chunks:           List of text strings to embed.
        model:            A loaded SentenceTransformer model.
        batch_size:       Number of chunks per inference batch.
        normalize:        L2-normalise embeddings (recommended for cosine similarity).
        task_instruction: Prepended instruction prefix (Gemma models support this).

    Returns:
        NumPy array of shape (len(chunks), embedding_dim).
    """
    if task_instruction:
        texts = [f"{task_instruction} {c}" for c in chunks]
    else:
        texts = chunks

    print(f"[*] Embedding {len(texts)} chunks (batch_size={batch_size}) …")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=normalize,
        show_progress_bar=True,
    )
    print(f"    Embeddings shape: {embeddings.shape}")
    return embeddings


def summarize_text(text:str) -> str:
    from transformers import pipeline
    summarizing_model = pipeline("summarization", "Falconsai/text_summarization")
    return summarizing_model(text, max_length=1800, min_length=30, do_sample=False)

def save_embeddings(
    chunks: list[str],
    embeddings: np.ndarray,
    output_path: str,
    metadata: dict | None = None,
) -> None:
    """
    Persist chunks + embeddings to disk.
      - Embeddings → <output_path>.npy
      - Chunks + metadata → <output_path>.json
    """
    base = Path(output_path)
    np.save(str(base) + ".npy", embeddings)

    payload = {
        "metadata": metadata or {},
        "model":    GEMMA_EMBEDDING_MODEL,
        "chunks":   [{"id": i, "text": c} for i, c in enumerate(chunks)],
    }
    with open(str(base) + ".json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[✓] Embeddings saved → {base}.npy  ({embeddings.shape})")
    print(f"[✓] Chunk index saved → {base}.json")


def load_embeddings(base_path: str) -> tuple[list[str], np.ndarray, dict]:
    """Load previously saved chunks and embeddings from disk."""
    base = Path(base_path)
    embeddings = np.load(str(base) + ".npy")
    with open(str(base) + ".json", "r", encoding="utf-8") as f:
        payload = json.load(f)
    chunks = [c["text"] for c in payload["chunks"]]
    return chunks, embeddings, payload.get("metadata", {})


def semantic_search(
    query: str,
    chunks: list[str],
    embeddings: np.ndarray,
    model,
    top_k: int = 5,
    task_instruction: str | None = "Represent this query for retrieval:",
) -> list[dict]:
    """
    Simple cosine-similarity search over embedded chunks.

    Returns top_k results as a list of dicts with keys: rank, score, text.
    """
    if task_instruction:
        query_text = f"{task_instruction} {query}"
    else:
        query_text = query

    query_emb = model.encode([query_text], normalize_embeddings=True)
    scores = (embeddings @ query_emb.T).flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]

    return [
        {"rank": rank + 1, "score": float(scores[i]), "text": chunks[i]}
        for rank, i in enumerate(top_indices)
    ]


# ── Full pipeline ─────────────────────────────────────────────────────────────

def pdf_to_embeddings(
    pdf_path: str,
    model_name: str = GEMMA_EMBEDDING_MODEL,
    chunk_size: int = 512,
    overlap: int = 64,
    batch_size: int = 32,
    force_ocr: bool = False,
    save_output: bool = True,
) -> dict:
    """
    End-to-end pipeline: PDF → text → chunks → Gemma embeddings.

    Returns:
        {
          "metadata":   dict,
          "chunks":     list[str],
          "embeddings": np.ndarray,
        }
    """
    # Step 1 — extract text
    pdf_result = preprocess_pdf(pdf_path, force_ocr=force_ocr, save_output=save_output)
    full_text  = pdf_result["text"]["combined"]

    # Step 2 — chunk
    print(f"[*] Chunking text (size={chunk_size}, overlap={overlap}) …")
    chunks = chunk_text(full_text, chunk_size=chunk_size, overlap=overlap)
    print(f"    Created {len(chunks)} chunks.")

    # Step 3 — embed
    model      = load_embedding_model(model_name)
    embeddings = embed_chunks(chunks, model, batch_size=batch_size)

    # Step 4 — save
    if save_output:
        base = Path(pdf_path).stem + "_embeddings"
        save_embeddings(chunks, embeddings, base, metadata=pdf_result["metadata"])

    return {
        "metadata":   pdf_result["metadata"],
        "chunks":     chunks,
        "embeddings": embeddings,
        "model":      model,
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Usage examples:

      # Extract text only
      python pdf_extractor.py document.pdf

      # Extract text + generate embeddings
      python pdf_extractor.py document.pdf --embed

      # Use OCR for scanned PDF + embed
      python pdf_extractor.py scanned.pdf --ocr --embed

      # Embed with a custom chunk size
      python pdf_extractor.py document.pdf --embed --chunk-size 256 --overlap 32

      # Use the free fallback model instead of Gemma (no HF login required)
      python pdf_extractor.py document.pdf --embed --model sentence-transformers/all-MiniLM-L6-v2

      # Search after embedding
      python pdf_extractor.py document.pdf --embed --query "What is the main conclusion?"
    """
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    args      = sys.argv[1:]
    pdf_file  = args[0]
    force_ocr = "--ocr"   in args
    do_embed  = "--embed" in args

    def _get_arg(flag, default):
        return args[args.index(flag) + 1] if flag in args else default

    ocr_lang   = _get_arg("--lang",       "eng")
    model_name = _get_arg("--model",      GEMMA_EMBEDDING_MODEL)
    chunk_size = int(_get_arg("--chunk-size", 512))
    overlap    = int(_get_arg("--overlap",    64))
    query      = _get_arg("--query",      None)

    if do_embed:
        result = pdf_to_embeddings(
            pdf_path=pdf_file,
            model_name=model_name,
            chunk_size=chunk_size,
            overlap=overlap,
            force_ocr=force_ocr,
        )

        if query:
            print(f"\n── Semantic Search: '{query}' ──────────────────")
            hits = semantic_search(query, result["chunks"], result["embeddings"], result["model"])
            for hit in hits:
                print(f"\n[{hit['rank']}] score={hit['score']:.4f}")
                print(hit["text"][:300] + ("…" if len(hit["text"]) > 300 else ""))
    else:
        result = preprocess_pdf(
            pdf_path=pdf_file,
            force_ocr=force_ocr,
            ocr_lang=ocr_lang,
        )
        preview = result["text"]["combined"][:500]
        print("\n── Text Preview ──────────────────────────────")
        print(preview + ("…" if len(result["text"]["combined"]) > 500 else ""))