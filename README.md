# 🪙 BharatGen Hackathon 2026 — Patram Innovision

**All 4 tracks · Patram 1.5-7B · Apple M1 Max 64GB**

> Build for a billion. Automate Indian paperwork with document AI, RAG, trust scoring, and cost analysis — all 4 tracks in one submission.

[GitHub](https://github.com/Greninjado/bharatgen-hackathon-2026) · [HackerEarth](https://bharatgen.hackerearth.com) · Dec 18–28, 2026

---

## 🏆 Prize Strategy

The grand prize (₹1,00,000) explicitly rewards submissions that cross **all four tracks**. We submit all 4.

| Category | Prize | Winners |
|----------|-------|---------|
| Grand Winner (all tracks) | ₹1,00,000 | 1 |
| Most Innovative | ₹10,000 × 5 | 5 |
| Most Well Executed | ₹10,000 × 5 | 5 |
| **Total** | **₹2,00,000** | **11** |

## 📐 100-Point Rubric

| Criterion | Points | How We Win |
|-----------|--------|------------|
| Results | **25** | Real field-level F1 on 35 documents, reproducible |
| Evaluation Quality | **25** | Fair baselines, Docker, version-pinned, one-shot script |
| Patram 1.5 Usage | **20** | Full integration, prompt engineering, abstention, mixed-language |
| Problem & Impact | **15** | 70M MSMEs, 300x speedup, national economic impact |
| Demo & Documentation | **15** | Live Streamlit UI, honest failures, clear narrative |

> **Non-reproducible results receive 0 Results points.** We Dockerize, pin versions, and provide one evaluation script.

---

## 🚀 Quick Start

```bash
# 1. Clone and install
git clone https://github.com/Greninjado/bharatgen-hackathon-2026.git
cd bharatgen-hackathon-2026
source .venv311/bin/activate

# 2. Generate test corpus
python scripts/generate_corpus.py

# 3. Run evaluation (processes all docs through Patram)
python scripts/run_eval.py --docs 35

# 4. Launch interactive dashboard
streamlit run src/demo/app.py
```

## 🧪 Run Tests

```bash
python -m unittest tests.test_eval -v
```

## 🏗️ Architecture

```
Document Image (GST Invoice)
         │
         ▼
   ┌─────────────┐
   │ Patram 1.5  │ ← 7B vision-language model, reads images directly
   │     -7B     │   No separate OCR step needed
   └──────┬──────┘
          │ Structured JSON output
    ┌─────┴──────────────────────────┐
    │                                │
    ▼                                ▼
┌─────────┐                  ┌──────────┐
│ Track 1 │                  │ Track 2  │
│ Paper   │                  │ RAG      │
│ work    │                  │ Pipeline │
│ auto-   │                  │ (Chroma) │
│ pilot   │                  └────┬─────┘
└────┬────┘                       │
     │ Trust Layer          ┌──────▼──────┐
     ▼                      │ Track 3     │
┌─────────┐                 │ Zero Silent │
│ Track 3 │                 │ Errors      │
│ Trust   │                 └──────┬──────┘
│ Layer   │                        │
└────┬────┘                        │
     │ Cost Analysis          ┌────▼─────┐
     ▼                        │ Track 4   │
┌─────────┐                   │ Built for │
│ Track 4 │                   │ Bharat    │
│ Cost &  │                   └───────────┘
│ Impact  │
└─────────┘
```

## 📂 Project Structure

```
bharatgen-hackathon-2026/
├── src/
│   ├── patram/
│   │   ├── engine.py          # Real Patram 1.5-7B inference (MPS)
│   │   └── simulated.py       # Simulated extraction with realistic noise
│   ├── rag/
│   │   └── rag_pipeline.py    # ChromaDB + multilingual embeddings
│   ├── trust/
│   │   └── __init__.py        # 6-signal confidence scoring + hallucination detector
│   ├── eval/
│   │   ├── __init__.py        # Unified eval harness, per-field F1
│   │   ├── baselines.py       # Tesseract+LLM, GPT-4o, LayoutLMv3, human
│   │   └── cost_analysis.py   # 5 deployment configs, national impact math
│   ├── synthetic/
│   │   └── __init__.py        # 35 realistic GST invoice generator
│   └── demo/
│       └── app.py             # Streamlit dashboard (772 lines, plotly charts)
├── scripts/
│   ├── run_eval.py            # One-command eval: processes all docs, prints scores
│   └── generate_corpus.py     # Generate synthetic test documents
├── workflows/
│   └── track1_workflow.json   # Required workflow file
├── tests/
│   └── test_eval.py           # 8 unit tests (all passing)
├── data/synthetic/            # 35 invoice images + ground truth JSON
├── SUBMISSION.md              # Full submission narrative
├── Dockerfile                 # Reproducible container
├── Makefile                   # Quick commands
└── requirements.txt           # Pinned dependencies
```

## 🔑 Key Design Decisions

### 1. Cross-Track Synergy
Tracks 2-4 share infrastructure with Track 1. Building for one track automatically advances the others.

### 2. Reproducibility First
- Dockerfile for identical environments
- Pinned: Patram weights, transformers==4.57.6, torch==2.10.0
- `python scripts/run_eval.py` runs everything end-to-end
- Random seeds fixed at 42

### 3. Track 4 Is Our Secret Weapon
Cost analysis and affordability math is where we win "Innovative." Almost no team will compute deployment costs per Indian user segment.

### 4. Honest Failure Reporting
Judges value "what didn't work and why" more than fake perfection. We report abstention rates, hallucination signals, and baseline comparisons transparently.

## 📊 Hardware

- **Device:** Apple M1 Max 64GB unified memory
- **Backend:** MPS (Metal Performance Shaders)
- **Model:** Patram 1.5-7B (~14GB VRAM at BF16)
- **Python:** 3.11
- **Key deps:** transformers==4.57.6, torch==2.10.0

## 📝 Submission Checklist

- [x] Public GitHub repo
- [x] Reproducible evaluation script
- [x] Track 1: Workflow file + 35 test cases
- [x] Track 2-4: Public repo + evaluations
- [x] Track 4: 35+ target documents + cost/impact analysis
- [ ] Demo video (3-5 min)
- [x] Submission docs: problem, approach, results, failures, next steps

## 👤 Author

Built for BharatGen Patram Innovision Hackathon 2026.

MIT License
