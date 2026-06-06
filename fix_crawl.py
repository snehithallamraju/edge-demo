"""
Drop-in replacement for the crawl + embed phases.
Uses direct httpx fetching instead of Crawl4AI browser — 
more reliable on Pi ARM for plain documentation sites.
Saves to /mnt/ssd/crawl-cache/ and indexes into /mnt/ssd/chromadb/
"""
import asyncio, httpx, os, re
from pathlib import Path

CRAWL_CACHE = "/mnt/ssd/crawl-cache"
CHROMA_DIR  = "/mnt/ssd/chromadb"
COLLECTION  = "edge_docs"
EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE  = 500
CHUNK_OVERLAP = 80

# Docs to fetch — plain HTTP GET, no JS rendering needed
TARGET_URLS = [
    ("chromadb_intro",    "https://docs.trychroma.com/getting-started"),
    ("llama_cpp_readme",  "https://raw.githubusercontent.com/abetlen/llama-cpp-python/main/README.md"),
    ("sentence_transformers", "https://raw.githubusercontent.com/UKPLab/sentence-transformers/master/README.md"),
    ("rpi_getting_started","https://raw.githubusercontent.com/raspberrypi/documentation/develop/documentation/asciidoc/computers/getting-started.adoc"),
    ("crawl4ai_readme",   "https://raw.githubusercontent.com/unclecode/crawl4ai/main/README.md"),
    ("edge_ai_notes",     None),  # synthetic — generated inline
]

SYNTHETIC = {
    "edge_ai_notes": """
# Edge AI on Raspberry Pi 5 — Reference Notes

## Installing ChromaDB on Raspberry Pi
pip install chromadb
ChromaDB runs as an embedded in-process database — no server needed.
Use PersistentClient to save the vector store to disk:
  client = chromadb.PersistentClient(path="/mnt/ssd/chromadb")

## Installing sentence-transformers
pip install sentence-transformers
Load the all-MiniLM-L6-v2 model locally:
  from sentence_transformers import SentenceTransformer
  model = SentenceTransformer('all-MiniLM-L6-v2')
  embeddings = model.encode(["your text here"])

## Installing llama-cpp-python on ARM64
Build with OpenBLAS for best performance on Pi 5:
  CMAKE_ARGS="-DLLAMA_BLAS=ON -DLLAMA_BLAS_VENDOR=OpenBLAS" \
  pip install llama-cpp-python --no-binary llama-cpp-python

## Running GGUF models offline
  from llama_cpp import Llama
  llm = Llama(model_path="/mnt/ssd/models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
              n_ctx=2048, n_threads=4, n_gpu_layers=0)
  output = llm("Your prompt here", max_tokens=256)

## OpenClaw hybrid routing
OpenClaw routes tasks between a local SLM and cloud APIs.
Simple tasks (summarise, classify, explain) route to the local Qwen3 model.
Complex tasks (search, real-time data, long reasoning) route to Gemini 3 Flash.
Configure via openclaw.config.json with local_model_path and gemini_api_key.

## Raspberry Pi 5 hardware specs
CPU: BCM2712, quad-core ARM Cortex-A76, 2.4 GHz
RAM: 8GB LPDDR4X unified memory
Storage: NVMe SSD HAT via PCIe x1 slot (nvme0n1)
OS: Raspberry Pi OS Lite 64-bit (Bookworm)
Inference speed: 8-12 tok/s for 1.5B Q4_K_M models

## RAG pipeline architecture
1. Crawl documentation with httpx → save as Markdown to disk
2. Chunk text into 500-character overlapping segments
3. Embed chunks with sentence-transformers (all-MiniLM-L6-v2) locally
4. Store embeddings in ChromaDB (PersistentClient on SSD)
5. At query time: embed query → cosine similarity search → top-K chunks → Llama.cpp prompt
"""
}

def clean_markdown(text: str) -> str:
    """Strip HTML tags and normalize whitespace."""
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\r\n', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text.strip()

def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start+size].strip())
        start += size - overlap
    return [c for c in chunks if len(c) > 60]

async def fetch_all():
    Path(CRAWL_CACHE).mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (compatible; EdgeAIDemo/1.0)"}
    
    async with httpx.AsyncClient(timeout=30, follow_redirects=True, headers=headers) as client:
        for slug, url in TARGET_URLS:
            out = Path(CRAWL_CACHE) / f"{slug}.md"
            if out.exists() and out.stat().st_size > 500:
                print(f"  SKIP  {slug} (cached, {out.stat().st_size:,} bytes)")
                continue

            if url is None:
                # Synthetic content
                out.write_text(SYNTHETIC.get(slug, ""), encoding="utf-8")
                print(f"  SYNTH {slug} ({out.stat().st_size:,} bytes)")
                continue

            print(f"  FETCH {url}")
            try:
                r = await client.get(url)
                r.raise_for_status()
                text = clean_markdown(r.text)
                if len(text) < 200:
                    print(f"  WARN  {slug} — too short ({len(text)} chars), skipping")
                    continue
                out.write_text(text, encoding="utf-8")
                print(f"  SAVED {slug}.md  ({len(text):,} chars)")
            except Exception as e:
                print(f"  ERR   {slug}: {e}")
                # Write synthetic fallback so embedding doesn't get empty
                fallback = SYNTHETIC.get(slug, f"# {slug}\n\nDocumentation for {slug}.")
                out.write_text(fallback, encoding="utf-8")
                print(f"  FALLB {slug} — used synthetic content")

def embed_and_store():
    import chromadb
    from sentence_transformers import SentenceTransformer

    md_files = list(Path(CRAWL_CACHE).glob("*.md"))
    if not md_files:
        print("ERROR: No markdown files in crawl cache."); return

    print(f"\n[Embed] Loading model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    
    # Delete and recreate to avoid stale empty chunks
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"}
    )

    total = 0
    for md_file in md_files:
        text = md_file.read_text(encoding="utf-8").strip()
        if len(text) < 100:
            print(f"  SKIP  {md_file.name} — too short after read")
            continue

        chunks = chunk_text(text)
        if not chunks:
            print(f"  SKIP  {md_file.name} — no chunks produced")
            continue

        source = md_file.stem
        print(f"  {source:<35} {len(chunks)} chunks")
        ids        = [f"{source}_{i}" for i in range(len(chunks))]
        embeddings = model.encode(chunks, show_progress_bar=False).tolist()
        metadatas  = [{"source": source, "chunk": i} for i in range(len(chunks))]

        collection.upsert(
            ids=ids, documents=chunks,
            embeddings=embeddings, metadatas=metadatas
        )
        total += len(chunks)

    print(f"\n[Embed] Done — {total} chunks indexed in ChromaDB at {CHROMA_DIR}")

async def main():
    print("\n=== Phase 1: Fetch docs ===\n")
    await fetch_all()
    print("\n=== Phase 2: Embed & index ===\n")
    embed_and_store()
    print("\n=== Done — ready for offline demo ===\n")

if __name__ == "__main__":
    asyncio.run(main())
