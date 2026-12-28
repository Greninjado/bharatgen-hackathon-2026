# Submission Form — Step-by-Step (BharatGen Patram Innovision 2026)

All assets are already built, deployed, and public. Just paste/upload into
the HackerEarth form in this order. ~5–10 minutes.

## 1. Title (max 80 chars)
```
Patram: Automated GST Invoice Processing — Extract, Search, Trust, Cost
```

## 2. Description (paste the compact 732-char version; if the form allows more, use the full one below it)
```
Patram automates the GST invoice lifecycle in one product. Upload a photo or scan; an open-weight 7B vision model (Patram 1.5-7B) reads it directly — no OCR — and returns structured JSON with a per-field confidence score. A deterministic trust layer (GSTIN check-digit + GST arithmetic) flags exactly which fields a human should review. The corpus is embedded into ChromaDB for RAG question-answering, and a cost model shows ₹0/doc self-hosted.

Reproducible: run scripts/run_eval.py --docs 35. Real Patram 1.5-7B scores 59.4% avg field F1 (95.4% oracle ceiling); the trust layer flags the 17.1% of fields it's unsure about. RAG MRR 0.43. 165 invoices/hour on an M1 Max.

One app, all four tracks: Extract · Search · Trust · Impact.
```
<details><summary>Full 1171-char version (use only if the form has no 800-char cap)</summary>

```
Patram automates the GST invoice lifecycle in one product: upload a photo or scan, and an open-weight 7B vision model (Patram 1.5-7B) reads it directly — no OCR — and returns structured JSON with a per-field confidence score. A deterministic trust layer (GSTIN check-digit + GST arithmetic) flags exactly which fields a human should review instead of shipping them silently. The corpus is embedded into ChromaDB so you can ask questions across every invoice (RAG), and a cost model shows ₹0/doc on self-hosted hardware from a ₹15K smartphone to an enterprise GPU.

Results are reproducible, not asserted: `python scripts/run_eval.py --docs 35` runs every track and records the engine that produced each number and the machine it ran on. On the clean 35-doc set, real Patram 1.5-7B inference scores 59.4% avg field F1 (vs. 95.4% for the label-matched oracle ceiling); we publish both, and the trust layer flags the 17.1% of fields it's unsure about. RAG retrieval measures MRR 0.43 / hit@5 60%. 165 invoices/hour on an M1 Max.

One app, all four tracks: Extract (Paperwork on Autopilot) · Search (Read Then Retrieve) · Trust (Trust The Math) · Impact (Deploy At Any Cost).
```
</details>

## 3. Theme
```
Paperwork on Autopilot
```

## 4. Snapshots (upload the 4 PNGs)
- `artifacts/snapshots/s1_extract.png` — Extract tab: original invoice → structured JSON with per-field confidence
- `artifacts/snapshots/s2_trust.png` — Trust tab: confidence + deterministic verification
- `artifacts/snapshots/s3_search.png` — Search tab: RAG question across the corpus
- `artifacts/snapshots/s4_impact.png` — Impact tab: cost & throughput model

(If the form wants fewer, use s1_extract + s3_search + s4_impact — 3 images is fine.)

## 5. Video URL (paste)
```
https://huggingface.co/datasets/Greninjado/bharatgen-patram-demo/resolve/main/patram_demo.mp4
```
74-second narrated demo (title → live Extract → Trust → Search → Impact → outro). Public, no login, stable HF CDN link.

## 6. Presentation (upload the PPTX)
- File: `artifacts/bharatgen_presentation.pptx` (~50 KB, well under 50 MB)
- 7 slides: title, problem, approach, **measured results** (live from the eval report), failures (honest 59.4% vs 95.4% gap + trust-layer story), impact, reproducibility
- Regenerate any time with `.venv311/bin/python scripts/make_deck.py`

## 7. Demo Link (paste)
```
https://huggingface.co/spaces/Greninjado/bharatgen-patram-demo-space
```
Public static demo page, no auth, never sleeps. Shows measured metrics, per-field F1 bars, a real extraction sample, the demo video inline, and links to the deck + GitHub source.

> Note: HF's free tier no longer allows live app Spaces without Pro, so this is a static *preview* of the demo, not the running Streamlit app. If you want the live app public before submitting: 2-min one-time option — log in at https://huggingface.co/spaces/new, pick your GitHub repo, point it at `src/demo/app.py` — the URL is the same and stays valid. Optional; the static link above satisfies "working link" today.

## 8. Repository URL (paste)
```
https://github.com/Greninjado/bharatgen-hackathon-2026
```
Latest commit pushed (`294c703`), includes SUBMISSION.md, README with real/sim comparison, eval pipeline, and all scripts.

## 9. Source Code (upload the zip)
- File: `artifacts/source-code.zip` (~1 MB) — full project without venv/artifacts.

## 10. Instructions to Run (paste)
```
Prerequisites: Python 3.11+ and HuggingFace access to bharatgenai/Patram1.5-7B.

1. git clone https://github.com/Greninjado/bharatgen-hackathon-2026
2. cd bharatgen-hackathon-2026
3. python -m venv .venv && source .venv/bin/activate
4. pip install -r requirements.txt
5. streamlit run src/demo/app.py
   → open http://localhost:8501, click "Generate Corpus", pick a sample, click "Extract".

Reproduce the full evaluation report (all four tracks, real-model or labeled simulation):
   python scripts/run_eval.py --docs 35
   → writes data/evaluation_report.txt/.json recording engine + hardware.

Docker: docker build -t patram . && docker run -p 8501:8501 patram
```

## Before you click "Submit"
- [ ] All 10 fields filled
- [ ] Video opens in a browser tab (30s check)
- [ ] Demo Link opens (30s check)
- [ ] PPTX + zip + 3–4 screenshots upload clean
- Deadline: **23:59 IST** — you have margin; submit a few minutes early for upload time.
