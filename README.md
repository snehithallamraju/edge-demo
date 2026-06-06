# Edge AI on Python: Building Offline & Hybrid LLM Systems

Practical patterns for running large language models on edge devices 
(Raspberry Pi 5, edge servers) using Python.

## Why This Exists

Cloud LLM inference is expensive (~$1,500/month for 50K API calls).
Local inference is viable now—if you know the trade-offs.

This repo shows:
- When to use local vs. cloud vs. hybrid
- Which models fit on constrained hardware
- Real benchmarks (latency, memory, accuracy loss)
- Failure modes we hit (and how to avoid them)

## Quick Start

```bash
pip install -r requirements.txt
python benchmarks/model_latency.py
```

## Real Numbers (RPi5 8GB + Hailo-8L)

| Model | Config | Load Time | Inference | Memory | Cost |
|-------|--------|-----------|-----------|--------|------|
| Gemma 2B | int4 | 340ms | 42ms/token | 2.1 GB | $180/mo |
| Mistral 7B | int8 | 850ms | 85ms/token | 4.2 GB | $288/mo |
| Cloud API (OpenAI) | – | – | 830ms total | – | $1,500/mo |

**What this tells you:** Local is slower per-query but cheaper at scale.

## Three Decision Frameworks

### 1. Local vs. Cloud Decision Matrix
See `docs/decision_matrix.md`

**TL;DR:** If [latency <200ms] AND [volume >500K/month], local wins.

### 2. Model Selection Table
See `benchmarks/results.json`

**TL;DR:** Mistral 7B int8 hits the sweet spot (low accuracy loss, fits on RPi5).

### 3. Routing Architecture
See `patterns/03_edge_cloud_router.py`

**TL;DR:** Simple heuristics (query length, complexity signals) outperform ML-based routing.

## Failure Modes (The Honest Part)

- ❌ VLM (Llava) on RPi5 → OOM on second image
- ❌ JEPA quantization → 40% accuracy drop
- ❌ Embedding bottleneck → 2.3s per query
- ❌ Hailo accelerator → Only ROI-positive above 500 inferences/session
- ❌ Long-context models → Degrade beyond training length

See `docs/FAILURE_MODES.md` for details and workarounds.

## How to Use This

**If you're deciding whether to go local:**
1. Read `docs/decision_matrix.md`
2. Run `benchmarks/model_latency.py` on your hardware
3. Check `benchmarks/results.json` for accuracy loss estimates

**If you're building offline RAG:**
1. Start with `patterns/02_rag_pipeline.py`
2. Adapt to your document set
3. Run `demos/offline_rag_demo.py`

**If you're doing hybrid:**
1. Use `patterns/03_edge_cloud_router.py` as a template
2. Adjust the routing heuristics for your use case
3. A/B test: measure latency/cost of different routing rules

## Hardware Tested

- Raspberry Pi 5 (8GB RAM)
- Hailo-8L AI accelerator
- USB SSD for model storage

Most code works on any ARM64 Linux (edge servers, cloud VMs).

## Context & Expertise

This repo reflects 18+ months of hands-on R&D:
- Built and configured RPi5 edge AI setup ($320 hardware, 60+ hours)
- Tested on real client datasets (finance, supply chain)
- Director of Data & Analytics at RSM; solving this problem for real consulting clients
- Recent public talk: "Designing AI That Works Offline" (Microsoft AI Innovators Hub, April 2025)

## License

MIT. Use freely, credit appreciated.

## Feedback

Issues/PRs welcome. This is a living reference—if you hit a failure mode not documented here, let me know.
