"""
============================================================================
SCENARIO 2: Hybrid Edge-Cloud Orchestration on Raspberry Pi 5
============================================================================
Talk: "Designing AI That Works Offline — Lessons from Building on the Edge"
      "Edge AI as a Security Control" — Cloud Security Alliance, Hyderabad

What this demo shows:
  - Pi acts as always-on orchestration agent
  - Task classifier routes: local (Qwen 0.5B) or cloud (Claude Haiku)
  - Routing decision is the security policy enforcement point
  - Human-in-the-loop Telegram approval gate before any cloud call
  - Cloud path uses Claude Haiku via Anthropic API (not Gemini)
  - Real-time search via Firecrawl /search endpoint (returns full page
    content + snippets in one call — no separate scrape step needed)

All paths point to external USB SSD at /mnt/ssd.

Setup:
  pip install requests anthropic llama-cpp-python

Usage:
  python3 scenario2_openclaw_hybrid.py --demo           # full demo both paths
  python3 scenario2_openclaw_hybrid.py --local  "..."   # force local path
  python3 scenario2_openclaw_hybrid.py --cloud  "..."   # force cloud path
  python3 scenario2_openclaw_hybrid.py --task   "..."   # auto-route
  python3 scenario2_openclaw_hybrid.py --config         # print config template
============================================================================
"""

import asyncio
import os
import sys
import time
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────
LOCAL_MODEL_PATH = "/mnt/ssd/home/pi/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
ANTHROPIC_KEY    = os.environ.get("ANTHROPIC_API_KEY", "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")
FIRECRAWL_KEY    = os.environ.get("FIRECRAWL_API_KEY", "fc-ba7052a4106445c8a269f96c2fed4253")
TELEGRAM_TOKEN   = os.environ.get("TELEGRAM_BOT_TOKEN", "8131085436:AAHmSUQyEBP_p5tgZ38GC-ZD8MnH8FgPD3M")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "539309246")

# Keywords that signal a task should stay local (sensitive / simple)
ROUTE_LOCAL_KEYWORDS = [
    "summarise", "summarize", "explain", "what is", "define", "describe",
    "list", "reword", "rephrase", "classify", "translate",
]

# Keywords that signal a task needs real-time cloud data
ROUTE_CLOUD_KEYWORDS = [
    "find", "search", "latest", "upcoming", "news", "today",
    "events", "current", "recent", "real-time",
]

DEMO_A = {
    "label":          "Demo A — Local path (offline)",
    "task":           "Summarise the key security benefits of using edge inference over cloud AI APIs",
    "expected_route": "local",
    "why":            "Simple summarisation — stays on-device, no API call, data never leaves Pi",
}

DEMO_B = {
    "label":          "Demo B — Cloud path with Firecrawl Search + Telegram approval gate",
    "task":           "Find the latest upcoming AI and cloud security events in Hyderabad in the next 60 days and draft a community post",
    "expected_route": "cloud",
    "why":            "Needs real-time data — routes to Firecrawl Search + Claude Haiku, Telegram approval before posting",
}


# ── Task Router ───────────────────────────────────────────────────────────────
def route_task(task: str) -> str:
    """
    Classify task as 'local' or 'cloud' based on keyword signals.

    Security framing:
      The routing decision is the policy enforcement point.
      Sensitive and simple tasks never leave the device.
      Only sanitised, pre-classified tasks are permitted to reach the cloud.

    In production: replace with a local classifier model that scores on
    sensitivity, context window requirements, and real-time data needs.
    """
    task_lower  = task.lower()
    cloud_score = sum(1 for kw in ROUTE_CLOUD_KEYWORDS if kw in task_lower)
    local_score = sum(1 for kw in ROUTE_LOCAL_KEYWORDS if kw in task_lower)

    if cloud_score > 0:
        return "cloud"
    if local_score > 0:
        return "local"
    return "local"   # default: keep on device


# ── Local Inference ───────────────────────────────────────────────────────────
def run_local_inference(task: str) -> dict:
    """
    Run task against Qwen2.5 0.5B via Llama.cpp. Fully offline.
    ~10-12 tok/s on Pi 5. No API keys. No data egress.
    """
    from llama_cpp import Llama

    print(f"\n  [LOCAL] Routing to Qwen2.5 0.5B via Llama.cpp")
    print(f"  [LOCAL] No internet required ✓  |  Data egress: 0 bytes\n")

    if not Path(LOCAL_MODEL_PATH).exists():
        print(f"  ERROR: Model not found at {LOCAL_MODEL_PATH}")
        return {"output": "[model not found]", "route": "local", "error": True}

    prompt = (
        "<|im_start|>system\n"
        "You are a concise assistant running offline on a Raspberry Pi 5. "
        "Complete the task accurately in 3-5 sentences.\n"
        "<|im_end|>\n"
        f"<|im_start|>user\nTask: {task}\n<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    llm = Llama(
        model_path=LOCAL_MODEL_PATH,
        n_ctx=1024, n_threads=4, n_gpu_layers=0, verbose=False,
    )

    t0, tokens = time.perf_counter(), []
    print("  Output: ", end="", flush=True)

    for chunk in llm(prompt, max_tokens=200, temperature=0.3,
                     stop=["<|im_end|>"], stream=True):
        token = chunk["choices"][0]["text"]
        tokens.append(token)
        print(token, end="", flush=True)

    elapsed   = time.perf_counter() - t0
    output    = "".join(tokens).strip()
    tok_count = len(output.split())

    print(f"\n\n  {tok_count} tokens | {elapsed:.1f}s | ~{tok_count/elapsed:.1f} tok/s | 0 API calls | Rs.0.00\n")

    return {
        "output":        output,
        "route":         "local",
        "elapsed_s":     round(elapsed, 2),
        "tok_per_sec":   round(tok_count / elapsed, 1) if elapsed > 0 else 0,
        "internet_used": False,
        "api_cost":      "Rs.0.00",
    }


# ── Firecrawl Search ─────────────────────────────────────────────────────────
async def firecrawl_search(query: str, count: int = 5) -> list[dict]:
    """
    Search via Firecrawl /v1/search REST endpoint using stdlib + requests.
    No SDK needed — just `requests` which ships with virtually every Pi.
    Returns search results with full page content in one call.
    2 credits per 10 results.

    Docs: https://docs.firecrawl.dev
    """
    import requests as req

    if not FIRECRAWL_KEY:
        print("  WARN: FIRECRAWL_API_KEY not set — using mock results\n")
        return _mock_search_results()

    print(f"  [FIRECRAWL] Searching: \"{query[:60]}...\"")

    try:
        resp = req.post(
            "https://api.firecrawl.dev/v1/search",
            headers={
                "Authorization": f"Bearer {FIRECRAWL_KEY}",
                "Content-Type":  "application/json",
            },
            json={
                "query": query,
                "limit": count,
                "scrapeOptions": {"formats": ["markdown"]},
            },
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()

        parsed = []
        for r in data.get("data", []):
            parsed.append({
                "title":    r.get("metadata", {}).get("title", r.get("title", "")),
                "url":      r.get("url", r.get("metadata", {}).get("sourceURL", "")),
                "desc":     r.get("metadata", {}).get("description", ""),
                "markdown": r.get("markdown", "")[:500],
            })

        print(f"  [FIRECRAWL] Got {len(parsed)} results with full page content ✓\n")
        return parsed

    except req.exceptions.ConnectionError:
        print("  ERROR: Cannot reach api.firecrawl.dev — no internet?")
        print("  Falling back to mock results\n")
        return _mock_search_results()

    except req.exceptions.HTTPError as e:
        status = e.response.status_code if e.response else "?"
        print(f"  ERROR: Firecrawl returned HTTP {status}")
        if status == 401:
            print("  Check your FIRECRAWL_API_KEY — get one at https://firecrawl.dev")
        elif status == 402:
            print("  Out of credits — check your Firecrawl plan")
        elif status == 429:
            print("  Rate limited — wait a moment and retry")
        print("  Falling back to mock results\n")
        return _mock_search_results()

    except Exception as e:
        print(f"  ERROR: Firecrawl search failed: {e}")
        print("  Falling back to mock results\n")
        return _mock_search_results()


def _mock_search_results() -> list[dict]:
    return [
        {
            "title":    "Cloud Security Alliance Hyderabad Chapter — May Meetup",
            "url":      "https://cloudsecurityalliance.org/chapters/hyderabad",
            "desc":     "Next CSA Hyderabad meetup covers AI security controls and zero-trust architecture. Registration open.",
            "markdown": "",
        },
        {
            "title":    "Microsoft AI Innovators Hub Hyderabad — June 2026",
            "url":      "https://community.microsoft.com/hyderabad-ai",
            "desc":     "Full-day AI practitioners event at HICC. Edge AI, Fabric, and Copilot tracks. Free registration.",
            "markdown": "",
        },
        {
            "title":    "CNCF Cloud Native Hyderabad — Monthly Meetup",
            "url":      "https://community.cncf.io/hyderabad",
            "desc":     "Monthly cloud native meetup covering Kubernetes, edge inference, and platform engineering.",
            "markdown": "",
        },
    ]


# ── Cloud Inference (Claude Haiku) ────────────────────────────────────────────
def _cloud_model_call(prompt: str) -> tuple[str, float]:
    """
    Cloud path: Claude Haiku via Anthropic API.
    Only non-sensitive, pre-classified tasks reach this path.
    The routing decision upstream is the security enforcement point.
    """
    import anthropic

    if not ANTHROPIC_KEY:
        print("  WARN: ANTHROPIC_API_KEY not set — using mock output\n")
        time.sleep(1.0)
        return (
            "Exciting news Hyderabad! CSA Hyderabad meets next month covering AI security controls. "
            "Microsoft AI Innovators Hub returns in June with edge AI and Copilot tracks. "
            "CNCF Cloud Native Hyderabad holds its monthly meetup this week at T-Hub. "
            "#HydTechEvents #Hyderabad #CloudSecurity #EdgeAI",
            1.0,
        )

    print("  [CLOUD] Routing to Claude Haiku via Anthropic API\n")
    client = anthropic.Anthropic(api_key=ANTHROPIC_KEY)
    t0     = time.perf_counter()
    msg    = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    elapsed = time.perf_counter() - t0
    print(f"  [CLOUD] Response received in {elapsed:.1f}s\n")
    return msg.content[0].text.strip(), elapsed


async def run_cloud_inference(task: str,
                               search_results: list[dict] = None) -> dict:
    print(f"\n  [CLOUD] Routing to Claude Haiku via Anthropic API")
    print(f"  [CLOUD] Internet required for this path\n")

    context_block = ""
    if search_results:
        context_parts = []
        for r in search_results:
            entry = f"- {r['title']}: {r['desc']} ({r['url']})"
            # Include Firecrawl's full page content when available
            if r.get("markdown"):
                entry += f"\n  Page excerpt: {r['markdown'][:300]}"
            context_parts.append(entry)
        context_block = "\n\nReal-time search results (via Firecrawl):\n" + "\n".join(context_parts)

    prompt = (
        f"You are an AI assistant helping the HydTechEvents community account in Hyderabad, India.\n"
        f"Draft a concise, engaging social media post about the following, based on the search results.\n\n"
        f"Task: {task}"
        f"{context_block}\n\n"
        f"Format: 3-5 sentences. Include event names and dates. "
        f"Add hashtags: #HydTechEvents #Hyderabad #CloudSecurity\n"
        f"Do not fabricate details not present in the search results."
    )

    output, elapsed = _cloud_model_call(prompt)

    print(f"  Output:\n  {output}\n")
    print(f"  {elapsed:.1f}s | Cloud API | Internet required\n")

    return {
        "output":        output,
        "route":         "cloud",
        "elapsed_s":     round(elapsed, 2),
        "internet_used": True,
        "model":         "claude-haiku-4-5-20251001",
        "search_engine": "firecrawl",
    }


# ── Telegram Approval Gate ────────────────────────────────────────────────────
async def send_telegram_approval(draft_post: str, task_context: str) -> None:
    """
    Human-in-the-loop gate. Every cloud-generated output is reviewed
    by a human before it's published or acted on.
    """
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("\n  [TELEGRAM] Token/Chat ID not configured.")
        print("  [TELEGRAM] In production this message would arrive on your phone:\n")
        print("  ┌──────────────────────────────────────────────────┐")
        print("  │  HydTechEvents Draft Post                        │")
        print("  │                                                  │")
        for line in (draft_post[:200] + "...").split(". "):
            if line.strip():
                print(f"  │  {line.strip()[:48]:<48}  │")
        print("  │                                                  │")
        print("  │  [✓ APPROVE]              [✗ REJECT]            │")
        print("  └──────────────────────────────────────────────────┘")
        print("\n  (Tap APPROVE → posts to Twitter/LinkedIn)\n")
        return

    import requests as req

    message_text = (
        "*HydTechEvents Draft Post*\n\n"
        f"{draft_post}\n\n"
        f"Task: _{task_context}_\n"
        "Reply /approve or /reject"
    )

    try:
        resp = req.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={
                "chat_id": int(TELEGRAM_CHAT_ID),
                "text": message_text,
                "parse_mode": "Markdown",
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()

        if data.get("ok"):
            print(f"  [TELEGRAM] Approval request sent ✓ — check your phone\n")
        else:
            print(f"  [TELEGRAM] API error: {data.get('description')}\n")

    except Exception as e:
        print(f"  [TELEGRAM] Failed to send: {e}\n")


# ── Orchestrator ──────────────────────────────────────────────────────────────
async def orchestrate(task: str, send_to_telegram: bool = True) -> dict:
    """
    Main orchestration loop.
    The routing decision is the security policy enforcement point:
    sensitive and simple tasks never leave the device.
    """
    print(f"\n  Task: \"{task}\"")
    route = route_task(task)
    print(f"  Route decision: {route.upper()}\n")

    if route == "local":
        result = run_local_inference(task)
    else:
        print(f"  [FIRECRAWL] Searching for real-time data...")
        search_results = await firecrawl_search(task)
        print(f"  [FIRECRAWL] Got {len(search_results)} results\n")
        result = await run_cloud_inference(task, search_results)

    if send_to_telegram and result.get("output"):
        await send_telegram_approval(result["output"], task)

    return result


# ── Full Demo ─────────────────────────────────────────────────────────────────
async def run_demo():
    print("\n  Hybrid Orchestration Demo")
    print("  The Pi classifies each task and routes it — local or cloud.\n")

    # Demo A: local path
    print("─" * 64)
    print(f"  {DEMO_A['label']}")
    print(f"  Why: {DEMO_A['why']}")
    print("─" * 64)
    result_a = await orchestrate(DEMO_A["task"], send_to_telegram=False)

    input("\n  Press ENTER to continue to Demo B (cloud path)...")

    # Demo B: cloud path + Telegram
    print("─" * 64)
    print(f"  {DEMO_B['label']}")
    print(f"  Why: {DEMO_B['why']}")
    print("─" * 64)
    result_b = await orchestrate(DEMO_B["task"], send_to_telegram=True)

    # Summary
    print("\n" + "═" * 64)
    print("  ROUTING SUMMARY")
    print("═" * 64)
    print(f"  Demo A: route={result_a.get('route'):<6} | time={result_a.get('elapsed_s')}s | internet={result_a.get('internet_used')}")
    print(f"  Demo B: route={result_b.get('route'):<6} | time={result_b.get('elapsed_s')}s | internet={result_b.get('internet_used')} | search=firecrawl")
    print()
    print("  Same Pi. Same orchestrator. Two backends.")
    print("  The routing layer decided what was permitted to leave the edge.")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────
async def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--demo"

    if mode == "--demo":
        await run_demo()

    elif mode == "--task":
        if len(sys.argv) < 3:
            print('Usage: python3 scenario2_openclaw_hybrid.py --task "your task"')
            sys.exit(1)
        await orchestrate(" ".join(sys.argv[2:]))

    elif mode == "--local":
        task = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else DEMO_A["task"]
        run_local_inference(task)

    elif mode == "--cloud":
        task = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else DEMO_B["task"]
        results = await firecrawl_search(task)
        await run_cloud_inference(task, results)

    elif mode == "--config":
        print(f"""
  Environment variables needed for full demo:
  ─────────────────────────────────────────────
  export ANTHROPIC_API_KEY="sk-ant-..."     # Claude Haiku cloud path
  export FIRECRAWL_API_KEY="fc-..."         # Firecrawl search (search + scrape in one call)
  export TELEGRAM_BOT_TOKEN="..."           # Approval gate (optional)
  export TELEGRAM_CHAT_ID="..."             # Your chat ID from @userinfobot

  pip install requests anthropic llama-cpp-python

  Add to ~/.bashrc to persist across reboots.

  Local model path : {LOCAL_MODEL_PATH}
  Firecrawl docs   : https://docs.firecrawl.dev
  Firecrawl pricing: 2 credits per 10 search results
  ─────────────────────────────────────────────
        """)

    else:
        print("Modes: --demo  --task  --local  --cloud  --config")


if __name__ == "__main__":
    asyncio.run(main())
