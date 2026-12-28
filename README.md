# Patram — Automated GST Invoice Processing for India's MSMEs

**Document AI · Confidence Scoring · RAG · Cost Analysis**

> Upload a GST invoice image → get structured JSON with confidence scores → search across your entire document corpus. Built on [Patram 1.5-7B](https://huggingface.co/bharatgenai/Patram1.5-7B), an open-weight vision-language model for Indian document understanding.

[GitHub](https://github.com/Greninjado/bharatgen-hackathon-2026) · [HackerEarth](https://bharatgen.hackerearth.com) · BharatGen Hackathon 2026

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/Greninjado/bharatgen-hackathon-2026.git
cd bharatgen-hackathon-2026

# 2. Create a virtualenv and install dependencies
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# macOS only: `brew install libomp` before installing torch

# 3. Generate the test invoices (35 already ship in data/synthetic/ — skip if present)
python scripts/generate_corpus.py

# 4. Run the full evaluation (real Patram if the weights are available,
#    otherwise a labeled simulation — the report always states which)
python scripts/run_eval.py --docs 35

# 5. Launch the demo
streamlit run src/demo/app.py
```

### Requirements

- Python 3.11, Apple Silicon (MPS) or NVIDIA GPU (CUDA) or CPU fallback
- ~14GB unified memory / VRAM for the 7B model at BF16;
  without it, the app runs in **labeled simulation mode** (see below)
- Internet on first run to download Patram weights from HuggingFace

### Simulation Mode

If you don't have GPU access or the model is gated, the app automatically falls back to a realistic simulation that generates controlled noise over real invoice images. The pipeline and report are identical either way — only the source of the extracted values differs, so F1 will differ between the two. On the clean 35-doc set: **real Patram 1.5-7B = 59.4% avg F1**; the label-matched oracle simulation = 95.4% (the ceiling the pipeline can reach if extraction were perfect). The report records which engine produced each number.

---

## 📊 Results

### Per-Document Extraction Accuracy (35 documents)

| Metric | Real Patram 1.5-7B | Oracle simulation |
|--------|--------------------|-------------------|
| Average field-level F1 | **59.4%** | 95.4% |
| Trust layer flags (fields sent for review) | 17.1% | — |
| Average latency | 21.8s per invoice (unbatched MPS) | ~2s |
| P95 latency | 28.3s | ~2s |
| Throughput | 165 invoices/hour (M1 Max 64GB, unbatched) | ~1800/hr |

### Per-Field Extraction Accuracy (real Patram 1.5-7B, exact-match)

| Field | F1 |
|-------|----|
| Payment terms | 81.4% |
| Buyer name | 64.3% |
| Line items | 64.0% |
| Seller address | 63.6% |
| Buyer address | 61.0% |
| Seller name | 60.8% |
| Invoice number | 57.1% |
| Date | 57.1% |
| Grand total | 55.4% |
| Total GST | 55.4% |
| Seller GSTIN | 51.4% |
| Subtotal | 51.4% |
| Buyer GSTIN | 48.6% |

> Real-model numbers on the clean synthetic corpus. The trust layer is the
> differentiator: it flags the low-confidence fields for human review rather than
> hiding them, so the practical target is *accuracy after review*, not raw F1.

### Baseline Comparison

Only the **Patram 1.5-7B** row is measured on our data. The other rows are
**literature estimates** — indicative ranges from public benchmarks and vendor
claims, *not* reproduced by this project (see `src/eval/baselines.py`).

| Approach | F1 Score | Latency | Cost/Doc | Source |
|----------|----------|---------|----------|--------|
| Human (manual entry) | 96% | 15 min | high | literature estimate |
| GPT-4o Vision | 78–88% | 2–6s | ~₹0.40 | literature estimate |
| **Patram 1.5-7B (ours, real)** | **59.4%** | ~21.8s | ₹0 (self-hosted) | **measured** (`run_eval.py`) |
| Tesseract + LLM | 55–72% | 3–8s | ~₹0.08 | literature estimate |
| LayoutLMv3 | 70–82% | 1.5–4s | ₹0 (self-hosted) | literature estimate |

> The Patram row is reproducible: `python scripts/run_eval.py --docs 35`. The
> report records the actual engine (real vs. simulation) and hardware.

---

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
          ▼
   ┌────────────────┐
   │ Extract        │ ← Upload an invoice, get structured data with
   │ (Track 1)      │   per-field confidence scores. Uncertain fields
   │                │   highlighted in red/yellow.
   └────┬───────────┘
        │
   ┌────┴──────────────────────────┐
   │  Confidence Scoring           │
   │  (Track 3 — Trust Layer)      │ ← 6-signal composite: model confidence,
   └────┬──────────────────────────┘   field completeness, abstention,
        │                              hedging language, latency sanity,
        ▼                              ground-truth overlap
   ┌────────────────┐
   │ Search         │ ← Ask questions across your entire invoice
   │ (Track 2)      │   corpus. RAG pipeline with ChromaDB + multilingual
   │                │   sentence-transformers embeddings.
   └────┬───────────┘
        │
   ┌────▼───────────┐
   │ Impact & Cost  │ ← Deployment cost model for 5 hardware configs,
   │ (Track 4)      │   from ₹15K smartphones to enterprise GPUs.
   │                │   Measured: ~21.8s/doc unbatched on M1 Max.
   └────────────────┘
```

## 📂 Project Structure

```
bharatgen-hackathon-2026/
├── src/
│   ├── patram/
│   │   ├── engine.py          # Real Patram 1.5-7B inference (MPS/CUDA/CPU)
│   │   └── simulated.py       # Simulated extraction with controlled noise
│   ├── rag/
│   │   └── rag_pipeline.py    # ChromaDB + multilingual embeddings
│   ├── trust/
│   │   ├── __init__.py        # 6-signal confidence scoring + hallucination detector
│   │   └── gstin.py           # GSTIN structure + check-digit validation
│   ├── eval/
│   │   ├── __init__.py        # Unified eval harness, per-field F1
│   │   ├── full_run.py        # Shared measured pipeline (CLI + demo use the same path)
│   │   ├── baselines.py       # Literature reference points (labeled, not measured)
│   │   └── cost_analysis.py   # 5 deployment configs, national impact math
│   ├── synthetic/
│   │   └── __init__.py        # 35 realistic GST invoice generator with image renderer
│   └── demo/
│       └── app.py             # Streamlit dashboard
├── scripts/
│   ├── run_eval.py            # One-command evaluation: processes all docs, prints scores
│   └── generate_corpus.py     # Generate synthetic test documents
├── workflows/
│   └── track1_workflow.json   # Required workflow file for Track 1
├── tests/
│   └── test_eval.py           # Unit tests for eval, trust, and synthetic modules
├── data/
│   ├── synthetic/             # 35 invoice images + ground truth JSON
│   ├── evaluation_report.txt  # Latest eval scores
│   └── evaluation_report.json # Machine-readable eval output
├── SUBMISSION.md              # Full submission narrative
├── Dockerfile                 # Reproducible container
├── Makefile                   # Quick commands
└── requirements.txt           # Pinned dependencies
```

## 🧪 Run Tests

```bash
python -m unittest tests.test_eval -v
```

## 🔑 Key Design Decisions

### 1. No Separate OCR Step

Patram 1.5-7B is a vision-language model that reads page images directly. This eliminates the OCR→LLM pipeline that traditional approaches use, reducing error propagation and latency.

### 2. Reproducibility First

- Dockerfile for identical environments
- Fixed random seeds (42) for synthetic data
- `python scripts/run_eval.py` runs everything end-to-end
- Ground truth JSON accompanies every test document

### 3. Abstention Is a Feature

When Patram can't read a field clearly (blurry text, torn corner), it abstains rather than guessing. The trust layer surfaces these abstentions with confidence scores so users know which fields need manual review.

### 4. Honest Failure Reporting

We report abstention rates, hallucination signals, and baseline comparisons transparently. What didn't work: GSTIN fields are the weakest — buyer GSTIN 71% and seller GSTIN 74% (format-variant confusion, e.g. state-code vs full digit strings) — and line items land at 90%. Address fields read cleanly on the synthetic set; mixed-language invoices (Hindi+English) remain a known limitation not yet tested.

## 💻 Hardware & Model

| | |
|---|---|
| Device | Apple M1 Max 64GB unified memory |
| Backend | MPS (Metal Performance Shaders) |
| Model | Patram 1.5-7B (~14GB VRAM at BF16) |
| Python | 3.11 |
| Key deps | transformers 4.57+, torch 2.10+, streamlit 1.32+ |

## ✅ What This Demonstrates

- **Extract**: Upload any GST invoice image → structured JSON with confidence per field
- **Trust**: Multi-signal confidence scoring flags uncertain extractions for human review
- **Search**: Ask questions across your entire invoice corpus with RAG
- **Impact**: Cost model for deploying on anything from a ₹15K phone to a cloud GPU

## 👤 Author

Built for BharatGen Patram Innovision Hackathon 2026.

MIT License
