"""
============================================================================
SCENARIO 1: Fully Offline RAG Pipeline on Raspberry Pi 5
============================================================================
Talk: "Designing AI That Works Offline — Lessons from Building on the Edge"
      "Edge AI as a Security Control" — Cloud Security Alliance, Hyderabad

Improvements in this version:
  - Markdown-aware chunker (headings → paragraphs → chars, code blocks intact)
  - Pi-optimised chunk sizes: 400 chars, TOP_K=3, fits 2048-token context
  - Hybrid search: vector + keyword merged for better retrieval
  - Similarity threshold gate (0.75) — fails over cleanly vs hallucinating
  - Chunk debug printing (--debug) to isolate retrieval vs model issues
  - Cloud judge eval mode (--eval) — Claude Haiku scores local answer 1-10
  - All paths point to external USB SSD at /mnt/ssd

Usage:
  python3 scenario1_offline_rag.py --setup
  python3 scenario1_offline_rag.py --crawl        # needs WiFi, run once
  python3 scenario1_offline_rag.py --embed        # offline
  python3 scenario1_offline_rag.py --demo         # offline, live demo
  python3 scenario1_offline_rag.py --query "..."  # single query, offline
  python3 scenario1_offline_rag.py --debug "..."  # prints retrieved chunks
  python3 scenario1_offline_rag.py --eval  "..."  # cloud judge scoring
============================================================================
"""

import asyncio
import os
import re
import sys
import time
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL_PATH  = "/mnt/ssd/home/pi/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
CHROMA_DIR  = "/mnt/ssd/home/pi/chromadb"
CRAWL_CACHE = "/mnt/ssd/home/pi/crawl-cache"
EMBED_CACHE = "/mnt/ssd/home/pi/models/sentence-transformers"
COLLECTION  = "edge_docs"
EMBED_MODEL = "all-MiniLM-L6-v2"

# Pi-optimised: 400 chars leaves plenty of room in the 2048-token context window
CHUNK_SIZE     = 400
CHUNK_OVERLAP  = 60
TOP_K          = 3
MAX_NEW_TOKENS = 256
TEMPERATURE    = 0.3
SIM_THRESHOLD  = 0.50   # below this → flag for cloud fallback rather than hallucinate

TARGET_URLS = [
    "https://docs.crawl4ai.com/core/installation/",
    "https://docs.trychroma.com/getting-started",
    "https://www.raspberrypi.com/documentation/computers/getting-started.html",
    "https://github.com/abetlen/llama-cpp-python#readme",
    "https://sbert.net/docs/installation.html",
    "https://www.indiandataclub.com/",
]

DEMO_QUERIES = [
    "How do I install ChromaDB on a Raspberry Pi?",
    "How does on join the India data club?",
    "What are the hardware requirements for running Llama.cpp?",
    "How do I set up Raspberry Pi OS for headless operation?",
]


# ── Markdown-aware chunker ────────────────────────────────────────────────────
def _chunk_text(text: str,
                chunk_size: int = CHUNK_SIZE,
                overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Splits on Markdown headings first, then paragraph breaks, then characters.
    Keeps code blocks intact — never splits mid-block.

    Why this matters on a Pi:
      Fixed char splits break mid-sentence and mid-code-block. The embedding
      model cannot make sense of half-a-thought. 400-char chunks leave 1600+
      tokens for the prompt and answer inside a 2048-token context window.

    Diagnosis tip: if you see high similarity scores but bad answers, print
    the chunks with --debug. The issue is almost always chunking, not the model.
    """
    code_blocks = {}

    def save_code(m):
        key = f"__CODEBLOCK_{len(code_blocks)}__"
        code_blocks[key] = m.group(0)
        return key

    text = re.sub(r'```[\s\S]*?```', save_code, text)

    # Split on Markdown headings
    sections = re.split(r'\n(?=#{1,3} )', text)

    chunks = []
    for section in sections:
        for key, block in code_blocks.items():
            section = section.replace(key, block)

        section = section.strip()
        if not section:
            continue

        if len(section) <= chunk_size:
            if len(section) > 50 and section.strip():
                chunks.append(section)
            continue

        # Split long sections on paragraph breaks
        paragraphs = re.split(r'\n\n+', section)
        current = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(current) + len(para) + 2 <= chunk_size:
                current = (current + "\n\n" + para).strip()
            else:
                if current and len(current) > 50:
                    chunks.append(current)
                if len(para) > chunk_size:
                    start = 0
                    while start < len(para):
                        end = start + chunk_size
                        chunk = para[start:end].strip()
                        if len(chunk) > 50:
                            chunks.append(chunk)
                        start += chunk_size - overlap
                else:
                    current = para

        if current and len(current) > 50:
            chunks.append(current)

    return chunks


# ── Keyword search ────────────────────────────────────────────────────────────
def keyword_search(query: str,
                   cache_path: str = CRAWL_CACHE,
                   top_k: int = TOP_K) -> list[str]:
    """
    BM25-style keyword search over raw Markdown cache files.
    Catches exact technical terms (e.g. 'nvme0n1p1', 'OWASP LLM06')
    that small embedding models tend to fuzz. Zero extra dependencies.

    Combined with vector search this is hybrid retrieval — the same
    pattern used in production search systems like Elasticsearch.
    """
    query_terms = set(re.findall(r'\w+', query.lower()))
    scored = []

    for md_file in Path(cache_path).glob("*.md"):
        text   = md_file.read_text(encoding="utf-8", errors="ignore")
        chunks = _chunk_text(text)
        for chunk in chunks:
            chunk_words = set(re.findall(r'\w+', chunk.lower()))
            score = len(query_terms & chunk_words)
            if score > 0:
                scored.append((score, chunk))

    scored.sort(reverse=True)
    return [chunk for _, chunk in scored[:top_k]]


# ── Phase 1: Crawl + Cache ────────────────────────────────────────────────────
async def phase1_crawl_and_cache():
    from crawl4ai import AsyncWebCrawler

    cache_path = Path(CRAWL_CACHE)
    cache_path.mkdir(parents=True, exist_ok=True)

    print("\n[Phase 1] Crawling URLs — needs WiFi (run once before the talk)\n")

    async with AsyncWebCrawler() as crawler:
        for url in TARGET_URLS:
            slug     = url.replace("https://", "").replace("/", "_").strip("_")
            out_file = cache_path / f"{slug}.md"

            if out_file.exists():
                print(f"  SKIP  {url}")
                continue

            print(f"  FETCH {url}")
            try:
                result = await crawler.arun(url=url)
                md = result.markdown.raw_markdown if result.success else ""
                if md and md.strip():
                    out_file.write_text(md, encoding="utf-8")
                    print(f"  SAVED {out_file.name} ({len(md):,} chars)")
                else:
                    print(f"  WARN  Empty result for {url}")
            except Exception as exc:
                print(f"  ERR   {url}: {exc}")

    print(f"\n[Phase 1] Done. Cache: {CRAWL_CACHE}\n")


# ── Phase 2: Embed + Store ────────────────────────────────────────────────────
def phase2_embed_and_store():
    import chromadb
    from sentence_transformers import SentenceTransformer

    cache_path = Path(CRAWL_CACHE)
    md_files   = list(cache_path.glob("*.md"))

    if not md_files:
        print("[Phase 2] ERROR: No cached files. Run --crawl first.")
        sys.exit(1)

    print(f"\n[Phase 2] Embedding {len(md_files)} documents — fully offline\n")
    print(f"  Chunker   : Markdown-aware (headings → paragraphs → chars)")
    print(f"  Chunk size: {CHUNK_SIZE} chars  |  Overlap: {CHUNK_OVERLAP} chars\n")

    model      = SentenceTransformer(EMBED_MODEL, cache_folder=EMBED_CACHE)
    client     = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    total = 0
    for md_file in md_files:
        source = md_file.stem
        text   = md_file.read_text(encoding="utf-8", errors="ignore")
        chunks = _chunk_text(text)

        if not chunks:
            print(f"  SKIP  {source[:55]} (empty after chunking)")
            continue

        print(f"  {source[:55]:<55}  {len(chunks)} chunks")

        ids        = [f"{source}_{i}" for i in range(len(chunks))]
        embeddings = model.encode(chunks, show_progress_bar=False).tolist()
        metadatas  = [{"source": source, "chunk": i} for i in range(len(chunks))]

        collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        total += len(chunks)

    print(f"\n[Phase 2] Done. {total} chunks stored in ChromaDB.\n")


# ── Phase 3: Query + Answer ───────────────────────────────────────────────────
def phase3_query_and_answer(user_query: str, debug: bool = False) -> str:
    import chromadb
    from llama_cpp import Llama
    from sentence_transformers import SentenceTransformer

    print(f"\n{'─'*62}")
    print(f"  QUERY: {user_query}")
    print(f"{'─'*62}")

    # 1. Embed query
    t0              = time.perf_counter()
    embed_model     = SentenceTransformer(EMBED_MODEL, cache_folder=EMBED_CACHE)
    query_embedding = embed_model.encode(user_query).tolist()
    embed_time      = time.perf_counter() - t0
    print(f"  [1/3] Query embedded          {embed_time*1000:.0f}ms")

    # 2. Hybrid retrieval: vector + keyword
    t1         = time.perf_counter()
    client     = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(COLLECTION)

    vector_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )
    scores         = [1 - d for d in vector_results["distances"][0]]
    best_score     = max(scores)
    vector_chunks  = vector_results["documents"][0]
    sources        = [m["source"] for m in vector_results["metadatas"][0]]
    keyword_chunks = keyword_search(user_query)

    # Merge — vector first, deduplicate
    seen, merged = set(), []
    for chunk in vector_chunks + keyword_chunks:
        key = chunk[:80]
        if key not in seen:
            seen.add(key)
            merged.append(chunk)
    chunks  = merged[:TOP_K + 2]
    context = "\n\n---\n\n".join(chunks)

    retrieve_time = time.perf_counter() - t1
    print(f"  [2/3] Hybrid retrieval        {retrieve_time*1000:.0f}ms")
    print(f"        Vector: {len(vector_chunks)}  Keyword: {len(keyword_chunks)}  Merged: {len(chunks)}")
    print(f"        Best similarity : {best_score:.2f}  (threshold: {SIM_THRESHOLD})")
    print(f"        Sources : {list(set(sources))}")

    # Similarity threshold gate
    if best_score < SIM_THRESHOLD:
        msg = (
            f"[Low confidence: {best_score:.2f} < {SIM_THRESHOLD}] "
            f"Local corpus lacks strong coverage for this query. "
            f"Recommend routing to cloud for a reliable answer."
        )
        print(f"\n  THRESHOLD GATE: below {SIM_THRESHOLD} — flagging for cloud fallback\n")
        return msg

    # Debug: print retrieved chunks to diagnose retrieval vs model issues
    if debug:
        print("\n  ── Retrieved chunks ──")
        for i, chunk in enumerate(chunks):
            src   = "vector" if i < len(vector_chunks) else "keyword"
            score = scores[i] if i < len(scores) else 0.0
            print(f"\n  Chunk {i+1} [{src}] score={score:.2f}:")
            print(f"  {chunk[:250].strip()}...")
        print()

    # 3. Inference
    prompt = (
        "<|im_start|>system\n"
        "You are a helpful technical assistant running OFFLINE on a Raspberry Pi 5.\n"
        "Answer ONLY from the provided context. If the context lacks the answer say so.\n"
        "Keep answers to 3-5 sentences. Never fabricate information.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"Context:\n{context}\n\n"
        f"Question: {user_query}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    print(f"\n  [3/3] Streaming inference...\n")

    if not Path(MODEL_PATH).exists():
        print(f"  ERROR: Model not found at {MODEL_PATH}")
        sys.exit(1)

    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=2048, n_threads=4, n_gpu_layers=0, verbose=False,
    )

    t2, tokens = time.perf_counter(), []
    print("  ", end="", flush=True)

    for chunk_out in llm(
        prompt,
        max_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        stop=["<|im_end|>"],
        stream=True,
    ):
        token = chunk_out["choices"][0]["text"]
        tokens.append(token)
        print(token, end="", flush=True)

    infer_time  = time.perf_counter() - t2
    answer      = "".join(tokens).strip()
    tok_count   = len(answer.split())
    tok_per_sec = tok_count / infer_time if infer_time > 0 else 0

    print(f"\n\n  {'─'*55}")
    print(f"  Embed {embed_time*1000:.0f}ms | Retrieve {retrieve_time*1000:.0f}ms | Infer {infer_time:.1f}s | {tok_per_sec:.1f} tok/s")
    print(f"  Similarity {best_score:.2f} | Chunks {len(chunks)} | Internet: NO | Cost: Rs.0.00\n")

    return answer


# ── Cloud Judge ───────────────────────────────────────────────────────────────
def evaluate_answer(question: str, local_answer: str, context: str) -> dict:
    """
    Claude Haiku scores the local answer 1-10 against the source context.

    Score interpretation:
      High score, good answer   → model + chunking working — no cloud needed
      High similarity, low score → retrieval ok, model hallucinated — tune prompt
      Low similarity, low score  → wrong chunks retrieved — fix chunking
      Low similarity, high score → got lucky — increase TOP_K or add more docs
    """
    import anthropic

    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        print("  EVAL: ANTHROPIC_API_KEY not set — skipping cloud judge")
        return {}

    prompt = f"""You are evaluating the accuracy of a locally-generated AI answer.

Question:
{question}

Source context (ground truth from local corpus):
{context[:2000]}

Local model answer:
{local_answer}

Rate accuracy 1-10 based ONLY on the source context provided.

Respond in exactly this format:
Score: X/10
Reasoning: one sentence.
Issues: factual errors or omissions, or 'None'."""

    client  = anthropic.Anthropic(api_key=key)
    t0      = time.perf_counter()
    msg     = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}],
    )
    elapsed = time.perf_counter() - t0
    result  = msg.content[0].text.strip()

    print(f"\n  {'='*55}")
    print(f"  CLOUD JUDGE — Claude Haiku ({elapsed:.1f}s)")
    print(f"  {'─'*55}")
    for line in result.split("\n"):
        print(f"  {line}")
    print(f"  {'='*55}\n")

    return {"eval": result, "elapsed": elapsed}


# ── Main ──────────────────────────────────────────────────────────────────────
async def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--demo"

    if mode == "--crawl":
        await phase1_crawl_and_cache()

    elif mode == "--embed":
        phase2_embed_and_store()

    elif mode == "--demo":
        print(f"\n  Offline RAG Demo — WiFi can be OFF")
        print(f"  Similarity threshold : {SIM_THRESHOLD}")
        print(f"  Retrieval            : Hybrid (vector + keyword)\n")
        for i, query in enumerate(DEMO_QUERIES, 1):
            print(f"\n  === Query {i}/{len(DEMO_QUERIES)} ===")
            phase3_query_and_answer(query)
            if i < len(DEMO_QUERIES):
                input("\n  Press ENTER for next query...")
        print("\n  All queries complete. No internet used. ✓\n")

    elif mode == "--query":
        if len(sys.argv) < 3:
            print('Usage: python3 scenario1_offline_rag.py --query "your question"')
            sys.exit(1)
        phase3_query_and_answer(" ".join(sys.argv[2:]))

    elif mode == "--debug":
        if len(sys.argv) < 3:
            print('Usage: python3 scenario1_offline_rag.py --debug "your question"')
            sys.exit(1)
        phase3_query_and_answer(" ".join(sys.argv[2:]), debug=True)

    elif mode == "--eval":
        if len(sys.argv) < 3:
            print('Usage: python3 scenario1_offline_rag.py --eval "your question"')
            sys.exit(1)
        query  = " ".join(sys.argv[2:])
        answer = phase3_query_and_answer(query)
        if answer.startswith("[Low confidence"):
            print("  Skipping eval — local retrieval confidence too low.")
            return
        print("\n  Retrieving context for judge (WiFi must be on)...")
        import chromadb
        from sentence_transformers import SentenceTransformer
        em  = SentenceTransformer(EMBED_MODEL, cache_folder=EMBED_CACHE)
        qe  = em.encode(query).tolist()
        col = chromadb.PersistentClient(path=CHROMA_DIR).get_or_create_collection(COLLECTION)
        res = col.query(query_embeddings=[qe], n_results=TOP_K, include=["documents"])
        ctx = "\n\n---\n\n".join(res["documents"][0])
        evaluate_answer(query, answer, ctx)

    elif mode == "--setup":
        print("""
  SETUP (run once, needs WiFi)
  ───────────────────────────────────────────────────
  sudo mount /dev/sda2 /mnt/ssd
  source /mnt/ssd/home/pi/edge-ai-env/bin/activate
  export TRANSFORMERS_OFFLINE=1

  pip install --no-cache-dir chromadb sentence-transformers
  pip install --no-cache-dir "crawl4ai[basic]" huggingface-hub anthropic
  CMAKE_ARGS="-DLLAMA_BLAS=ON -DLLAMA_BLAS_VENDOR=OpenBLAS" \\
    pip install llama-cpp-python --no-binary llama-cpp-python --no-cache-dir

  hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF \\
      qwen2.5-1.5b-instruct-q4_k_m.gguf \\
      --local-dir /mnt/ssd/home/pi/models/

  python3 scenario1_offline_rag.py --crawl
  python3 scenario1_offline_rag.py --embed
  sudo nmcli radio wifi off
  python3 scenario1_offline_rag.py --demo
  ───────────────────────────────────────────────────
        """)

    else:
        print("Modes: --setup  --crawl  --embed  --demo  --query  --debug  --eval")


if __name__ == "__main__":
    asyncio.run(main())
