"""
scenario3_vision_rag.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Vision-Augmented RAG — Edge AI Demo (Scenario 3)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Usage:
  python3 scenario3_vision_rag.py capture             # scan doc with camera
  python3 scenario3_vision_rag.py query "your question"
  python3 scenario3_vision_rag.py demo                # guided demo mode
  python3 scenario3_vision_rag.py clear               # reset collection

Requirements:
  source /home/pi/hailo-apps/venv_hailo_apps/bin/activate
"""

import sys, os, time, threading, signal
from pathlib import Path
from datetime import datetime

# ── Parse OUR args FIRST — strip sys.argv so Hailo's argparse sees nothing ───
OUR_ARGS  = sys.argv[1:]
MODE      = OUR_ARGS[0].lower() if OUR_ARGS else "help"
QUERY_STR = " ".join(OUR_ARGS[1:]) if len(OUR_ARGS) > 1 else ""
sys.argv  = [sys.argv[0]]

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH    = "/home/pi/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
CHROMA_DIR    = "/home/pi/chromadb"
EMBED_MODEL   = "all-MiniLM-L6-v2"
EMBED_CACHE   = "/home/pi/models/sentence-transformers"
COLLECTION    = "vision_docs"
CAPTURE_SECS  = 15
CHUNK_SIZE    = 300
CHUNK_OVERLAP = 50
TOP_K         = 3
MAX_TOKENS    = 256
TEMPERATURE   = 0.3

# ── Text Chunker ──────────────────────────────────────────────────────────────
def chunk_text(text):
    chunks, start = [], 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end].strip())
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return [c for c in chunks if len(c) > 30 and c.strip()]

# ── Phase 1: OCR Capture ──────────────────────────────────────────────────────
def phase1_capture_ocr(duration_secs=CAPTURE_SECS):
    print(f"\n{'━'*60}")
    print(f"  [Phase 1] Vision Capture — Hailo PaddleOCR")
    print(f"{'━'*60}")
    print(f"\n  ► Point camera at your document")
    print(f"  ► Scanning for {duration_secs} seconds...\n")

    # Import Hailo components
    try:
        sys.path.insert(0, "/home/pi/hailo-apps")
        import hailo
        from hailo_apps.python.pipeline_apps.paddle_ocr.paddle_ocr_pipeline import GStreamerPaddleOCRApp
        from hailo_apps.python.core.gstreamer.gstreamer_app import app_callback_class
        from hailo_apps.python.core.common.buffer_utils import get_caps_from_pad
    except ImportError as e:
        print(f"  ERROR: {e}")
        print(f"  Ensure venv active: source /home/pi/hailo-apps/venv_hailo_apps/bin/activate")
        sys.exit(1)

    # ── user_data class matching exact Hailo spec ─────────────────────────────
    class OcrCollector(app_callback_class):
        def __init__(self):
            super().__init__()
            self.captured   = []
            self.seen       = set()
            self.start_time = time.time()
            self.duration   = duration_secs
            self.done       = False

        def add_text(self, text):
            t = text.strip()
            if t and t not in self.seen:
                self.seen.add(t)
                self.captured.append(t)

        def is_expired(self):
            return time.time() - self.start_time > self.duration

    user_data = OcrCollector()

    # ── Callback matching exact Hailo signature: (element, buffer, user_data) ─
    def app_callback(element, buffer, user_data):
        if buffer is None:
            return

        # Stop collecting after duration — pipeline will be killed by timer
        if user_data.is_expired():
            return

        try:
            roi = hailo.get_roi_from_buffer(buffer)
            detections = roi.get_objects_typed(hailo.HAILO_DETECTION)

            for det in detections:
                label = det.get_label()
                confidence = det.get_confidence()

                if label == "text_region" and confidence > 0.12:
                    ocr_objects = det.get_objects_typed(hailo.HAILO_CLASSIFICATION)
                    text_result = ""

                    for cls in ocr_objects:
                        if cls.get_classification_type() == "text_region":
                            text_result = cls.get_label()
                            break
                    if not text_result and len(ocr_objects) > 0:
                        text_result = ocr_objects[0].get_label()

                    if text_result and text_result.strip():
                        user_data.add_text(text_result)

        except Exception:
            pass  # silently skip malformed buffers

    # ── Progress printer (background thread) ──────────────────────────────────
    def print_progress():
        while not user_data.is_expired():
            remaining = max(0, duration_secs - (time.time() - user_data.start_time))
            print(f"\r  ⏱  {remaining:4.1f}s remaining | Lines captured: {len(user_data.seen)}",
                  end="", flush=True)
            time.sleep(0.5)

    progress_thread = threading.Thread(target=print_progress, daemon=True)
    progress_thread.start()

    # ── Timer kills pipeline after duration (SIGINT to main thread) ───────────
    def kill_after_duration():
        time.sleep(duration_secs + 1)
        # Save captured text before killing
        import json
        Path("/home/pi/ocr_temp.json").write_text(
            json.dumps(list(user_data.captured))
        )
        os.kill(os.getpid(), signal.SIGINT)

    timer_thread = threading.Thread(target=kill_after_duration, daemon=True)
    timer_thread.start()

    # ── Run pipeline on MAIN thread ───────────────────────────────────────────
    try:
        app = GStreamerPaddleOCRApp(app_callback, user_data)
        app.run()
    except KeyboardInterrupt:
        import json
        saved = Path("/home/pi/ocr_temp.json")
        if saved.exists():
            user_data.captured = json.loads(saved.read_text())
            saved.unlink()
        pass  # expected — triggered by timer thread
    except Exception as e:
        print(f"\n  Pipeline stopped: {e}")

    print(f"\n\n  ✓ Captured {len(user_data.captured)} unique text lines\n")

    if not user_data.captured:
        print("  ⚠  No text detected. Try:")
        print("     - Better lighting on document")
        print("     - Hold document flat and steady")
        print("     - Move camera closer (~30cm)\n")
        sys.exit(1)

    # Preview
    print("  Preview of captured text:")
    print("  " + "─"*50)
    for line in user_data.captured[:10]:
        print(f"  {line}")
    if len(user_data.captured) > 10:
        print(f"  ... and {len(user_data.captured)-10} more lines")
    print("  " + "─"*50)

    return "\n".join(user_data.captured)

# ── Phase 2: Index OCR Text into ChromaDB ────────────────────────────────────
def phase2_index_text(raw_text, doc_label=None):
    import chromadb
    from sentence_transformers import SentenceTransformer

    print(f"\n{'━'*60}")
    print(f"  [Phase 2] Indexing into ChromaDB — fully offline")
    print(f"{'━'*60}\n")

    label  = doc_label or f"doc_{datetime.now().strftime('%H%M%S')}"
    chunks = chunk_text(raw_text)

    if not chunks:
        print("  ERROR: Text too short to index.")
        sys.exit(1)

    print(f"  Document label : {label}")
    print(f"  Chunks created : {len(chunks)}")

    t0         = time.perf_counter()
    model      = SentenceTransformer(EMBED_MODEL, cache_folder=EMBED_CACHE)
    embeddings = model.encode(chunks, show_progress_bar=False).tolist()
    embed_time = time.perf_counter() - t0

    client     = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"}
    )
    ids       = [f"{label}_{i}" for i in range(len(chunks))]
    metadatas = [{"source": label, "chunk": i,
                  "captured_at": datetime.now().isoformat()}
                 for i in range(len(chunks))]
    collection.upsert(ids=ids, documents=chunks,
                      embeddings=embeddings, metadatas=metadatas)

    print(f"  ✓ Indexed {len(chunks)} chunks in {embed_time*1000:.0f}ms")
    print(f"  ✓ Stored in ChromaDB collection: '{COLLECTION}'\n")
    return len(chunks)

# ── Phase 3: Query LLM with RAG Context ──────────────────────────────────────
def phase3_query(user_query):
    import chromadb
    from llama_cpp import Llama
    from sentence_transformers import SentenceTransformer

    print(f"\n{'━'*60}")
    print(f"  QUERY: {user_query}")
    print(f"{'━'*60}")

    client     = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(COLLECTION)
    count      = collection.count()

    if count == 0:
        print("\n  ⚠  No documents indexed yet.")
        print("  Run:  python3 scenario3_vision_rag.py capture\n")
        return

    print(f"  Searching across {count} indexed chunks...\n")

    t0          = time.perf_counter()
    embed_model = SentenceTransformer(EMBED_MODEL, cache_folder=EMBED_CACHE)
    q_embedding = embed_model.encode(user_query).tolist()
    embed_time  = time.perf_counter() - t0
    print(f"  [1/3] Query embedded           {embed_time*1000:.0f}ms")

    t1       = time.perf_counter()
    results  = collection.query(query_embeddings=[q_embedding],
                                n_results=min(TOP_K, count))
    ret_time = time.perf_counter() - t1
    chunks   = results["documents"][0]
    sources  = list(set(m["source"] for m in results["metadatas"][0]))
    context  = "\n\n---\n\n".join(chunks)
    print(f"  [2/3] Retrieved {len(chunks)} chunks          {ret_time*1000:.0f}ms")
    print(f"        Sources: {sources}")

    if not Path(MODEL_PATH).exists():
        print(f"\n  ERROR: Model not found at {MODEL_PATH}")
        sys.exit(1)

    prompt = (
        "<|im_start|>system\n"
        "You are a helpful assistant running OFFLINE on a Raspberry Pi 5 with a Hailo AI accelerator.\n"
        "The context below was extracted from a physical document using a camera and OCR.\n"
        "Answer ONLY from the provided context. If the answer is not there, say so clearly.\n"
        "Keep answers concise — 2-4 sentences.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"Document context (from camera OCR):\n{context}\n\n"
        f"Question: {user_query}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    print(f"  [3/3] Running Qwen 2.5 inference...\n")

    llm    = Llama(model_path=MODEL_PATH, n_ctx=2048, n_threads=4,
                   n_gpu_layers=0, verbose=False)
    tokens = []
    t2     = time.perf_counter()

    print("  ", end="", flush=True)
    for chunk in llm(prompt, max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
                     stop=["<|im_end|>"], stream=True):
        token = chunk["choices"][0]["text"]
        tokens.append(token)
        print(token, end="", flush=True)

    infer_time  = time.perf_counter() - t2
    answer      = "".join(tokens).strip()
    tok_per_sec = len(answer.split()) / infer_time if infer_time > 0 else 0

    print(f"\n\n  {'─'*55}")
    print(f"  Embed: {embed_time*1000:.0f}ms  |  Retrieve: {ret_time*1000:.0f}ms  "
          f"|  Infer: {infer_time:.1f}s  |  ~{tok_per_sec:.1f} tok/s")
    print(f"  Internet: NO  |  Cloud: NO  |  API cost: ₹0.00")
    print(f"  {'─'*55}\n")
    return answer

# ── Clear Collection ──────────────────────────────────────────────────────────
def clear_collection():
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION)
        print(f"\n  ✓ Cleared '{COLLECTION}' from ChromaDB\n")
    except Exception:
        print(f"\n  Collection '{COLLECTION}' was already empty\n")

# ── Demo Mode ─────────────────────────────────────────────────────────────────
def demo_mode():
    print("""
╔══════════════════════════════════════════════════════════════╗
║       Scenario 3: Vision-Augmented RAG — Edge AI Demo        ║
║                                                              ║
║  Hailo NPU + PaddleOCR + ChromaDB + Qwen 2.5 LLM            ║
║  Zero cloud. Zero internet. Runs on Raspberry Pi 5.          ║
╚══════════════════════════════════════════════════════════════╝
    """)

    demo_queries = [
        "What is the main topic of this document?",
        "Summarise the key points from the document",
        "What names or organisations are mentioned?",
        "What dates or numbers appear in the document?",
    ]

    input("  Step 1: Place document in front of camera. Press ENTER when ready...")
    raw_text = phase1_capture_ocr(duration_secs=CAPTURE_SECS)

    input("\n  Step 2: Index captured text. Press ENTER to continue...")
    phase2_index_text(raw_text)

    print("\n  Step 3: Querying document with local LLM...\n")
    for i, q in enumerate(demo_queries, 1):
        print(f"\n  === Demo Query {i}/{len(demo_queries)} ===")
        phase3_query(q)
        if i < len(demo_queries):
            input("\n  Press ENTER for next query...")

    print("\n  ✓ Demo complete. No internet was used at any point.\n")

# ── Help ──────────────────────────────────────────────────────────────────────
def print_help():
    print("""
Usage:
  python3 scenario3_vision_rag.py capture          Scan document via camera
  python3 scenario3_vision_rag.py query "text"     Ask question about document
  python3 scenario3_vision_rag.py demo             Guided demo mode
  python3 scenario3_vision_rag.py clear            Reset vision collection

Example workflow:
  python3 scenario3_vision_rag.py capture
  python3 scenario3_vision_rag.py query "what company is this invoice from?"
  python3 scenario3_vision_rag.py demo
    """)

# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if MODE == "capture":
        raw_text = phase1_capture_ocr()
        phase2_index_text(raw_text)
        print("  ✓ Done. Now run:\n"
              "  python3 scenario3_vision_rag.py query \"your question\"\n")

    elif MODE == "query":
        if not QUERY_STR:
            print('\n  Usage: python3 scenario3_vision_rag.py query "your question"\n')
        else:
            phase3_query(QUERY_STR)

    elif MODE == "demo":
        demo_mode()

    elif MODE == "clear":
        clear_collection()

    else:
        print_help()
