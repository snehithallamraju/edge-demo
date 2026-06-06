import asyncio, os, sys, time
from datetime import datetime
from pathlib import Path

MODEL_PATH  = "/home/pi/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
CHROMA_DIR  = "/home/pi/chromadb"
CRAWL_CACHE = "/home/pi/crawl-cache"
COLLECTION  = "edge_docs"
EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_CACHE = "/home/pi/models/sentence-transformers"
CHUNK_SIZE    = 500
CHUNK_OVERLAP = 80
TOP_K         = 4
MAX_NEW_TOKENS = 256
TEMPERATURE    = 0.3

TARGET_URLS = [
    "https://docs.crawl4ai.com/core/installation/",
    "https://docs.trychroma.com/getting-started",
    "https://www.raspberrypi.com/documentation/computers/getting-started.html",
    "https://github.com/abetlen/llama-cpp-python#readme",
    "https://sbert.net/docs/installation.html",
    "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
]

DEMO_QUERIES = [
    "What are the OWASP top risks for LLM applications related to data leakage?",
    "How do I install ChromaDB on a Raspberry Pi?",
    "What is the difference between cosine and dot product similarity in vector search?",
    "How do I set up Raspberry Pi OS for headless operation?",
    "What are the hardware requirements for running Llama.cpp?",
]

def _chunk_text(text):
    chunks, start = [], 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end].strip())
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return [c for c in chunks if len(c) > 50 and c.strip()]

async def phase1_crawl_and_cache():
    from crawl4ai import AsyncWebCrawler
    cache_path = Path(CRAWL_CACHE)
    cache_path.mkdir(parents=True, exist_ok=True)
    print("\n[Phase 1] Crawling URLs - needs internet\n")
    async with AsyncWebCrawler() as crawler:
        for url in TARGET_URLS:
            slug = url.replace("https://", "").replace("/", "_").strip("_")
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

def phase2_embed_and_store():
    import chromadb
    from sentence_transformers import SentenceTransformer
    cache_path = Path(CRAWL_CACHE)
    md_files   = list(cache_path.glob("*.md"))
    if not md_files:
        print("[Phase 2] ERROR: No cached files. Run --crawl first.")
        sys.exit(1)
    print(f"\n[Phase 2] Embedding {len(md_files)} documents - fully offline\n")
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
            print(f"  SKIP  {source[:55]} (empty)")
            continue
        print(f"  {source[:55]:<55}  {len(chunks)} chunks")
        ids        = [f"{source}_{i}" for i in range(len(chunks))]
        embeddings = model.encode(chunks, show_progress_bar=False).tolist()
        metadatas  = [{"source": source, "chunk": i} for i in range(len(chunks))]
        collection.upsert(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)
        total += len(chunks)
    print(f"\n[Phase 2] Done. {total} chunks in ChromaDB at: {CHROMA_DIR}\n")

def phase3_query_and_answer(user_query):
    import chromadb
    from llama_cpp import Llama
    from sentence_transformers import SentenceTransformer
    print(f"\n{'─'*60}")
    print(f"  QUERY: {user_query}")
    print(f"{'─'*60}")
    t0 = time.perf_counter()
    embed_model     = SentenceTransformer(EMBED_MODEL, cache_folder=EMBED_CACHE)
    query_embedding = embed_model.encode(user_query).tolist()
    embed_time      = time.perf_counter() - t0
    print(f"  [1/3] Query embedded          {embed_time*1000:.0f}ms")
    t1         = time.perf_counter()
    client     = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(COLLECTION)
    results    = collection.query(query_embeddings=[query_embedding], n_results=TOP_K)
    retrieve_time = time.perf_counter() - t1
    chunks  = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    context = "\n\n---\n\n".join(chunks)
    print(f"  [2/3] Retrieved {TOP_K} chunks         {retrieve_time*1000:.0f}ms")
    print(f"        Sources: {list(set(sources))}")
    prompt = (
        "<|im_start|>system\n"
        "You are a helpful technical assistant running OFFLINE on a Raspberry Pi 5.\n"
        "Answer ONLY from the provided context. If the context lacks the answer say so.\n"
        "Keep answers to 3-5 sentences.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"Context:\n{context}\n\nQuestion: {user_query}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    print(f"  [3/3] Running inference (streaming)...\n")
    if not Path(MODEL_PATH).exists():
        print(f"  ERROR: Model not found at {MODEL_PATH}")
        sys.exit(1)
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=2048, n_threads=4, n_gpu_layers=0, verbose=False,
    )
    t2 = time.perf_counter()
    tokens = []
    print("  ", end="", flush=True)
    for chunk in llm(prompt, max_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE,
                     stop=["<|im_end|>"], stream=True):
        token = chunk["choices"][0]["text"]
        tokens.append(token)
        print(token, end="", flush=True)
    infer_time  = time.perf_counter() - t2
    answer      = "".join(tokens).strip()
    tok_count   = len(answer.split())
    tok_per_sec = tok_count / infer_time if infer_time > 0 else 0
    print(f"\n\n  Embed: {embed_time*1000:.0f}ms  |  Retrieve: {retrieve_time*1000:.0f}ms  |  Infer: {infer_time:.1f}s  |  Speed: ~{tok_per_sec:.1f} tok/s")
    print(f"  Internet needed : NO  |  API cost: Rs.0.00\n")
    return answer

async def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--demo"
    if mode == "--crawl":
        await phase1_crawl_and_cache()
    elif mode == "--embed":
        phase2_embed_and_store()
    elif mode == "--demo":
        print("\n  Offline RAG Demo - WiFi can be OFF\n")
        for i, q in enumerate(DEMO_QUERIES, 1):
            print(f"\n  === Query {i}/{len(DEMO_QUERIES)} ===")
            phase3_query_and_answer(q)
            if i < len(DEMO_QUERIES):
                input("\n  Press ENTER for next query...")
        print("\n  All queries complete. No internet used.\n")
    elif mode == "--query":
        if len(sys.argv) < 3:
            print('Usage: python3 scenario1_offline_rag.py --query "your question"')
            sys.exit(1)
        phase3_query_and_answer(" ".join(sys.argv[2:]))
    else:
        print("Modes: --crawl  --embed  --demo  --query \"...\"")

if __name__ == "__main__":
    asyncio.run(main())
