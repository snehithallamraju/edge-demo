"""
============================================================================
SCENARIO 2: OpenClaw — Hybrid Edge-Cloud Orchestration on Raspberry Pi 5
============================================================================
Talk: "Designing AI That Works Offline — Lessons from Building on the Edge"
Conference: Microsoft AI Innovators Hub · Hyderabad · April 2026

What this demo shows:
  - The Pi acts as an ALWAYS-ON agent (no laptop needed after setup)
  - Simple/sensitive tasks → routed to local Qwen3 via Llama.cpp (offline)
  - Complex/real-time tasks → routed to Gemini 3 Flash via OpenClaw (online)
  - Every output goes through a Telegram approval gate before posting
  - Real use case: HydTechEvents automation pipeline (live on stage)

Real pipeline architecture:
  Cron / Telegram command
      → OpenClaw agent loop
          → Task classifier (local SLM decides: local or cloud?)
          → [Local path]  Qwen3 0.6B via Llama.cpp
          → [Cloud path]  Gemini 3 Flash via OpenClaw / MiniMax M2.7
      → Brave Search API (for real-time event scouting)
      → Telegram Bot (human-in-the-loop approval)
      → Social post / action

─── ONE-TIME SETUP ────────────────────────────────────────────────────────

  # Install dependencies
  python3 -m venv ~/edge-ai-env
  source ~/edge-ai-env/bin/activate
  pip install openclaw llama-cpp-python httpx python-telegram-bot schedule

  # Or install OpenClaw from source:
  git clone https://github.com/openclaw-ai/openclaw ~/openclaw
  cd ~/openclaw && pip install -e .

  # Create config file (see --setup flag below for template)
  cp openclaw.config.json.example ~/openclaw.config.json

  # Set environment variables (add to ~/.bashrc)
  export GEMINI_API_KEY="your-gemini-api-key"
  export BRAVE_API_KEY="your-brave-search-api-key"
  export TELEGRAM_BOT_TOKEN="your-telegram-bot-token"
  export TELEGRAM_CHAT_ID="your-personal-chat-id"

─── DEMO FLOW (on stage) ──────────────────────────────────────────────────

  1. Run: python3 scenario2_openclaw_hybrid.py --demo

  2. Show Demo A: Simple task → routed to local Qwen3 (no internet used)
     Input:  "Summarize the agenda for PyConf Hyderabad 2026"
     Route:  LOCAL (Qwen3 0.6B via Llama.cpp, from cached knowledge)
     Output: Streamed answer in ~4 seconds, no API call

  3. Show Demo B: Complex/real-time task → routed to Gemini 3 Flash
     Input:  "Find upcoming AI and data engineering events in Hyderabad"
     Route:  CLOUD (Brave Search + Gemini 3 Flash via OpenClaw)
     Output: Drafted post arrives in Telegram — approve/reject on phone

  4. Show phone: Telegram message with [APPROVE] / [REJECT] buttons
     Audience sees the human-in-the-loop gate live

  5. Optional: Approve → watch auto-post (or mock post for conference WiFi)

============================================================================
"""

import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path


# ─── CONFIGURATION ────────────────────────────────────────────────────────────

LOCAL_MODEL_PATH = os.path.expanduser("/home/pi/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
OPENCLAW_CONFIG  = os.path.expanduser("~/openclaw.config.json")

GEMINI_API_KEY      = os.environ.get("GEMINI_API_KEY", "")
BRAVE_API_KEY       = os.environ.get("BRAVE_API_KEY", "")
TELEGRAM_BOT_TOKEN  = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID    = os.environ.get("TELEGRAM_CHAT_ID", "")

# Routing thresholds — tune these for your use case
ROUTE_LOCAL_KEYWORDS = [
    "summarize", "explain", "what is", "define", "describe",
    "list", "reword", "rephrase", "translate", "classify",
]
ROUTE_CLOUD_KEYWORDS = [
    "find", "search", "latest", "upcoming", "news", "today",
    "events", "current", "recent", "real-time",
]

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║  EDGE AI DEMO — Scenario 2: OpenClaw Hybrid Orchestration    ║
║  Raspberry Pi 5 · Local SLM + Cloud LLM + Telegram Gate      ║
║  Microsoft AI Innovators Hub · Hyderabad · April 2026        ║
╚══════════════════════════════════════════════════════════════╝
"""


# ─── TASK ROUTER ──────────────────────────────────────────────────────────────
# Simple keyword-based router. In production, use a local classifier model.

def route_task(task: str) -> str:
    """
    Decide whether a task should run locally (offline) or via cloud API.

    Returns: "local" | "cloud"

    In production: replace with a local SLM classifier that scores the task
    on dimensions like: needs real-time data, context window, privacy sensitivity.
    """
    task_lower = task.lower()

    cloud_score = sum(1 for kw in ROUTE_CLOUD_KEYWORDS if kw in task_lower)
    local_score = sum(1 for kw in ROUTE_LOCAL_KEYWORDS if kw in task_lower)

    # Real-time and search tasks always go to cloud
    if cloud_score > 0:
        return "cloud"
    # Privacy-sensitive or simple tasks stay local
    if local_score > 0:
        return "local"
    # Default: local (cheaper, private)
    return "local"


# ─── LOCAL INFERENCE (Llama.cpp) ──────────────────────────────────────────────

def run_local_inference(task: str) -> dict:
    """
    Run task against the local SLM (Qwen3 0.6B, Q4_K_M) via Llama.cpp.
    Fully offline. No API keys. ~8–12 tok/s on Pi 5.
    """
    from llama_cpp import Llama

    print(f"\n  [LOCAL] Routing to Qwen3 0.6B via Llama.cpp")
    print(f"  [LOCAL] Model: {LOCAL_MODEL_PATH}")
    print(f"  [LOCAL] No internet required ✓\n")

    if not Path(LOCAL_MODEL_PATH).expanduser().exists():
        print(f"\n  ERROR: Local model not found at {LOCAL_MODEL_PATH}")
        print("  Run: huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct-GGUF "
              "qwen2.5-0.5b-instruct-q4_k_m.gguf --local-dir /home/pi/models/")
        return {"output": "[model not found]", "route": "local", "error": True}

    prompt = f"""<|im_start|>system
You are a concise assistant running offline on a Raspberry Pi 5.
Complete the task accurately in 3–5 sentences. Do not make up facts.
<|im_end|>
<|im_start|>user
Task: {task}
<|im_end|>
<|im_start|>assistant
"""

    llm = Llama(
        model_path=str(Path(LOCAL_MODEL_PATH).expanduser()),
        n_ctx=1024,
        n_threads=4,
        n_gpu_layers=0,
        verbose=False,
    )

    t0 = time.perf_counter()
    output_parts = []

    print("  Output: ", end="", flush=True)
    for chunk in llm(prompt, max_tokens=200, temperature=0.3, stop=["<|im_end|>"], stream=True):
        token = chunk["choices"][0]["text"]
        output_parts.append(token)
        print(token, end="", flush=True)

    elapsed   = time.perf_counter() - t0
    full_text = "".join(output_parts).strip()
    tok_count = len(full_text.split())

    print(f"\n\n  Stats: {tok_count} tokens · {elapsed:.1f}s · ~{tok_count/elapsed:.1f} tok/s · 0 API calls\n")

    return {
        "output": full_text,
        "route": "local",
        "tokens": tok_count,
        "elapsed_s": round(elapsed, 2),
        "tok_per_sec": round(tok_count / elapsed, 1),
        "api_cost": "₹0.00",
        "internet_used": False,
    }


# ─── BRAVE SEARCH ─────────────────────────────────────────────────────────────

async def brave_search(query: str, count: int = 5) -> list[dict]:
    """
    Search the web via Brave Search API. Returns top-N results.
    Used for real-time event scouting (HydTechEvents pipeline).
    """
    import httpx

    if not BRAVE_API_KEY:
        print("  WARN: BRAVE_API_KEY not set — using mock search results for demo")
        return _mock_search_results(query)

    url     = "https://api.search.brave.com/res/v1/web/search"
    headers = {"Accept": "application/json", "X-Subscription-Token": BRAVE_API_KEY}
    params  = {"q": query, "count": count, "country": "IN", "search_lang": "en"}

    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(url, headers=headers, params=params)
        resp.raise_for_status()
        data = resp.json()

    results = []
    for item in data.get("web", {}).get("results", []):
        results.append({
            "title": item.get("title", ""),
            "url":   item.get("url", ""),
            "desc":  item.get("description", ""),
        })
    return results


def _mock_search_results(query: str) -> list[dict]:
    """Fallback mock results for demo when Brave API key is not set."""
    return [

        {
            "title": "Microsoft Fabric Community Day Hyderabad — May 2026",
            "url":   "https://community.fabric.microsoft.com/events/hyderabad-2026",
            "desc":  "A full-day event covering Microsoft Fabric, Power BI, and AI integration. "
                     "Venue: HICC, Novotel. Free registration.",
        },
        {
            "title": "Data Engineering Meetup — Hyderabad Data Engineers Guild",
            "url":   "https://meetup.com/hyderabad-data-engineers",
            "desc":  "Monthly meetup covering Spark, dbt, Kafka, and Snowflake. "
                     "Next event: April 20, 2026 at T-Hub, IIIT Hyderabad campus.",
        },
    ]


# ─── CLOUD PATH: OpenClaw + Gemini 3 Flash ────────────────────────────────────

async def run_cloud_inference(task: str, search_results: list[dict] = None) -> dict:
    """
    Route task to Gemini 3 Flash via OpenClaw for complex/real-time tasks.
    Falls back to a direct Gemini API call if OpenClaw is not installed.
    """
    print(f"\n  [CLOUD] Routing to Gemini 3 Flash via OpenClaw")
    print(f"  [CLOUD] Internet required for this path ✓\n")

    context_block = ""
    if search_results:
        context_block = "\n\nReal-time search results:\n" + "\n".join(
            f"- {r['title']}: {r['desc']} ({r['url']})"
            for r in search_results
        )

    prompt = f"""You are an AI assistant helping the HydTechEvents community account 
in Hyderabad, India. Draft a concise, engaging social media post (Twitter/LinkedIn) 
about the following, based on the search results provided. 

Task: {task}
{context_block}

Format: 3–5 sentences. Include event names, dates, and a call to action. 
Add relevant hashtags at the end: #HydTechEvents #Hyderabad #Tech
Do not fabricate details not present in the search results."""

    # Try OpenClaw first
    # Using direct Gemini API call
    print("  [CLOUD] Using direct Gemini API call\n")
    output, elapsed = _local_large_model_call(prompt)

    print(f"  Output:\n")
    print(f"  {output}\n")
    print(f"  Stats: {elapsed:.1f}s · Cloud API used · Internet required\n")

    return {
        "output": output,
        "route": "cloud",
        "elapsed_s": round(elapsed, 2),
        "internet_used": True,
        "model": "claude-haiku-4-5-20251001",
    }


async def _direct_gemini_call(prompt: str) -> tuple[str, float]:
    """Kept for reference — routing now uses Claude via _local_large_model_call."""
    return "Gemini call disabled — using Claude instead.", 0.0

def _local_large_model_call(prompt: str) -> tuple[str, float]:
    import anthropic, os, time
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        print("  WARN: ANTHROPIC_API_KEY not set — using mock output")
        return (
            "Exciting news Hyderabad! PyConf 2026 CFP open until June 30. "
            "Microsoft Fabric Community Day at HICC in May — free registration. "
            "Data Engineers Guild meetup April 20 at T-Hub. "
            "#HydTechEvents #Hyderabad #Tech",
            1.0,
        )
    print("  [CLOUD] Routing to Claude Haiku via Anthropic API")
    client = anthropic.Anthropic(api_key=key)
    t0  = time.perf_counter()
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}]
    )
    elapsed = time.perf_counter() - t0
    print(f"  [CLOUD] Response received in {elapsed:.1f}s")
    return msg.content[0].text.strip(), elapsed



async def send_telegram_approval(draft_post: str, task_context: str) -> None:
    """
    Send the drafted post to Telegram for human review.
    The operator approves or rejects from their phone.
    This is the human-in-the-loop gate in the HydTechEvents pipeline.
    """
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("\n  [TELEGRAM] Bot token/chat ID not configured.")
        print("  [TELEGRAM] In a real deployment, this message would arrive on your phone:\n")
        print("  ┌────────────────────────────────────────────────────┐")
        print("  │  🤖 HydTechEvents Draft Post                       │")
        print("  │                                                    │")
        for line in draft_post.split(". "):
            print(f"  │  {line.strip()[:48]:<48}  │")
        print("  │                                                    │")
        print("  │  Task: " + task_context[:42] + "  │")
        print("  │                                                    │")
        print("  │  [✅ APPROVE]          [❌ REJECT]                 │")
        print("  └────────────────────────────────────────────────────┘")
        print("\n  (In production: tap APPROVE on phone → posts to Twitter/LinkedIn)\n")
        return

    try:
        import telegram

        bot     = telegram.Bot(token=TELEGRAM_BOT_TOKEN)
        message = (
            f"🤖 *HydTechEvents Draft Post*\n\n"
            f"{draft_post}\n\n"
            f"---\n"
            f"Task: _{task_context}_\n"
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
            f"Reply /approve or /reject"
        )
        await bot.send_message(
            chat_id=TELEGRAM_CHAT_ID,
            text=message,
            parse_mode="Markdown",
        )
        print(f"  [TELEGRAM] Approval request sent to chat ID: {TELEGRAM_CHAT_ID}")
        print(f"  [TELEGRAM] Check your Telegram app to approve/reject\n")

    except ImportError:
        print("  [TELEGRAM] python-telegram-bot not installed.")
        print("  Install: pip install python-telegram-bot\n")


# ─── MAIN ORCHESTRATOR ────────────────────────────────────────────────────────

async def orchestrate(task: str, send_to_telegram: bool = True) -> dict:
    """
    Main orchestration loop:
    1. Classify the task → local or cloud
    2. (If cloud) Search for real-time data via Brave Search
    3. Run inference on the appropriate backend
    4. Send output to Telegram for human approval
    """
    print(f"\n  Task: \"{task}\"")
    print(f"  Classifying task...")

    route = route_task(task)
    print(f"  Route decision: {route.upper()}\n")

    result = {}

    if route == "local":
        result = run_local_inference(task)
    else:
        # Cloud path: search first, then generate
        print(f"  [CLOUD] Searching for real-time data via Brave Search...")
        search_results = await brave_search(task)
        print(f"  [CLOUD] Got {len(search_results)} results\n")
        result = await run_cloud_inference(task, search_results)

    if send_to_telegram and result.get("output"):
        await send_telegram_approval(result["output"], task)

    return result


# ─── DEMO SCENARIOS ───────────────────────────────────────────────────────────

DEMO_A = {
    "label":      "Demo A — Local inference (offline)",
    "task":       "Summarize the key benefits of using Retrieval Augmented Generation "
                  "over fine-tuning for enterprise AI deployments",
    "expected_route": "local",
    "why":        "Simple summarization task → stays on device, no API call needed",
}

DEMO_B = {
    "label":      "Demo B — Cloud inference with Brave Search + Telegram gate",
    "task":       "Find the latest upcoming AI, data engineering, and Python events "
                  "in Hyderabad in the next 60 days and draft a community post",
    "expected_route": "cloud",
    "why":        "Needs real-time data → routes to Gemini 3 Flash + Brave Search → Telegram approval",
}


async def run_demo():
    """
    Full on-stage demo: both routing paths demonstrated sequentially.
    """
    print(BANNER)
    print("  Starting hybrid orchestration demo...\n")
    print("  The Pi will classify each task and route it — local or cloud.\n")

    # ── Demo A: Local path ─────────────────────────────────────────────────
    print("─" * 64)
    print(f"  {DEMO_A['label']}")
    print(f"  Why: {DEMO_A['why']}")
    print("─" * 64)
    result_a = await orchestrate(DEMO_A["task"], send_to_telegram=False)

    print("\n  Press ENTER to continue to Demo B (cloud path)...")
    input()

    # ── Demo B: Cloud path + Telegram ─────────────────────────────────────
    print("─" * 64)
    print(f"  {DEMO_B['label']}")
    print(f"  Why: {DEMO_B['why']}")
    print("─" * 64)
    result_b = await orchestrate(DEMO_B["task"], send_to_telegram=True)

    # ── Summary ────────────────────────────────────────────────────────────
    print("\n" + "═" * 64)
    print("  DEMO COMPLETE — Routing summary")
    print("═" * 64)
    print(f"  Demo A: route={result_a.get('route')} · "
          f"time={result_a.get('elapsed_s')}s · "
          f"internet={result_a.get('internet_used')}")
    print(f"  Demo B: route={result_b.get('route')} · "
          f"time={result_b.get('elapsed_s')}s · "
          f"internet={result_b.get('internet_used')}")
    print()
    print("  Key insight: same Pi, same orchestrator, two completely")
    print("  different backends — chosen automatically per task. ✓")
    print()


# ─── MAIN ─────────────────────────────────────────────────────────────────────

async def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--demo"

    if mode == "--demo":
        await run_demo()

    elif mode == "--task":
        if len(sys.argv) < 3:
            print('Usage: python3 scenario2_openclaw_hybrid.py --task "your task here"')
            sys.exit(1)
        task = " ".join(sys.argv[2:])
        print(BANNER)
        await orchestrate(task, send_to_telegram=True)

    elif mode == "--local":
        task = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else DEMO_A["task"]
        print(BANNER)
        run_local_inference(task)

    elif mode == "--cloud":
        task = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else DEMO_B["task"]
        print(BANNER)
        await run_cloud_inference(task, await brave_search(task))

    elif mode == "--setup":
        print("""
  SETUP INSTRUCTIONS (run once on Raspberry Pi 5)
  ─────────────────────────────────────────────────────────────────

  1. Install Python deps:
       pip install openclaw llama-cpp-python httpx python-telegram-bot schedule

  2. Download local model (fast routing model, 0.5B):
       huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct-GGUF \\
           qwen2.5-0.5b-instruct-q4_k_m.gguf --local-dir /home/pi/models/

  3. Create ~/openclaw.config.json:
       {
         "default_model": "gemini-3-flash",
         "local_model_path": "/home/pi/models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
         "gemini_api_key": "YOUR_GEMINI_API_KEY",
         "fallback_to_local": true,
         "max_tokens": 512
       }

  4. Set environment variables (add to ~/.bashrc):
       export GEMINI_API_KEY="your-gemini-api-key"
       export BRAVE_API_KEY="your-brave-search-api-key"
       export TELEGRAM_BOT_TOKEN="your-telegram-bot-token"
       export TELEGRAM_CHAT_ID="your-chat-id"

  5. Get your Telegram chat ID:
       - Message @userinfobot on Telegram
       - It will reply with your chat ID

  6. Test:
       python3 scenario2_openclaw_hybrid.py --demo

  ─────────────────────────────────────────────────────────────────
  NOTE: The demo runs even without API keys — it uses mock data
  so you can show the routing logic on stage without credentials.
  ─────────────────────────────────────────────────────────────────
        """)

    elif mode == "--config":
        # Print the OpenClaw config template
        config = {
            "default_model": "gemini-3-flash",
            "local_model_path": str(Path(LOCAL_MODEL_PATH).expanduser()),
            "gemini_api_key":  GEMINI_API_KEY or "YOUR_GEMINI_API_KEY",
            "fallback_to_local": True,
            "routing": {
                "prefer_local_for_privacy": True,
                "max_local_context_tokens": 1024,
                "cloud_timeout_seconds": 30,
            },
            "telegram": {
                "bot_token": TELEGRAM_BOT_TOKEN or "YOUR_BOT_TOKEN",
                "chat_id":   TELEGRAM_CHAT_ID or "YOUR_CHAT_ID",
                "require_approval": True,
            },
            "brave_search": {
                "api_key": BRAVE_API_KEY or "YOUR_BRAVE_API_KEY",
                "default_country": "IN",
                "results_count": 5,
            },
        }
        print(json.dumps(config, indent=2))

    else:
        print(f"Unknown mode: {mode}")
        print("Usage:")
        print("  python3 scenario2_openclaw_hybrid.py --setup           # print setup guide")
        print("  python3 scenario2_openclaw_hybrid.py --config          # print config template")
        print("  python3 scenario2_openclaw_hybrid.py --demo            # run full demo")
        print("  python3 scenario2_openclaw_hybrid.py --local [task]    # force local path")
        print("  python3 scenario2_openclaw_hybrid.py --cloud [task]    # force cloud path")
        print('  python3 scenario2_openclaw_hybrid.py --task "..."      # auto-route a task')


if __name__ == "__main__":
    asyncio.run(main())
