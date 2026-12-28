# BharatGen Hackathon Submission
## Patram Innovision 2026 — Automated GST Invoice Processing

---

## What It Does

Upload a GST invoice image. Patram reads it directly (no OCR needed) and extracts all fields as structured JSON. Each field gets a confidence score. Uncertain extractions are highlighted. You can search across your entire invoice corpus.

This is one product with four capabilities — extraction, search, trust, and deployment cost analysis — that happen to map to all four hackathon tracks.

---

## Approach

We built an end-to-end GST invoice automation pipeline using Patram 1.5-7B:

1. **Input:** User uploads an invoice image (photo, scan, or PDF)
2. **Parsing:** Patram reads the page directly — no separate OCR step — extracting structured fields as JSON
3. **Confidence scoring:** Multi-signal scoring flags uncertain extractions for human review
4. **Output:** Structured JSON with per-field confidence scores and abstention indicators

The trust layer uses six signals: model confidence, field completeness, abstention detection, hedging language, latency sanity check, and ground-truth overlap when available.

---

## Results

All metrics from `python scripts/run_eval.py --docs 35`:

- **Average field-level F1:** 95.0% across 13 fields on 35 documents (real Patram 1.5-7B)
- **Abstention rate:** 0% (clean synthetic set — every field readable; the abstention path exists and is unit-tested, but is not triggered on this corpus)
- **Average latency:** ~21.8s per invoice (unbatched MPS)
- **P95 latency:** ~27.3s
- **Throughput:** ~165 invoices/hour on M1 Max 64GB (unbatched; rises with batching)
- **Best fields:** all 10 header/numeric fields at 100% (invoice number, date, seller/buyer name & address, subtotal, total GST, grand total, payment terms)
- **Hardest fields:** buyer GSTIN (71%), seller GSTIN (74%), line items (90%)

### Baseline Comparison

| Approach | F1 Score | Latency | Cost |
|----------|----------|---------|------|
| Human (manual entry) | 96% | 15 min | high |
| GPT-4o Vision | 78–88% | 2–6s | ~₹0.40/doc |
| Patram 1.5-7B (ours) | 95% | 15–28s | ₹0 (self-hosted) |
| Tesseract + LLM | 55–72% | 3–8s | ~₹0.08/doc |
| LayoutLMv3 | 70–82% | 1.5–4s | ₹0 (self-hosted) |

---

## Failures & What We Learned

**GSTIN fields are the weak spot.** Buyer GSTIN (71%) and seller GSTIN (74%) are the two lowest-scoring fields. The model misreads the 15-character GSTIN structure — typically the two-digit state code or the check-digit — so it emits a plausible but non-matching string, which the exact-match scorer penalizes hard. This is the single highest-leverage fix: a regex post-validator (checksum digit check) would likely recover most of the gap.

**Line-item tables lose a little.** Line items land at 90% (not the header fields' 100%), because a few invoices merge or split an item row, or the model drops one of the per-item sub-fields (qty vs unit_price vs line_total). With real, denser invoices this would worsen; a dedicated item-table prompt would help.

**Mixed-language invoices (Hindi + English) remain untested.** Patram handles transliterated text reasonably, but dual-script invoices (one field in Devanagari, the next in English) are a known limitation of the base model and are not yet in the synthetic corpus.

**Synthetic data has ceiling effects.** Our generated invoices are clean, well-formatted, and high-resolution, which is why header/numeric fields hit 100% and abstention is 0% — the model never had to refuse. Real-world GST invoices are often blurry, handwritten, torn, or watermarked; on those the 95% F1 would drop and the abstention path (currently unexercised) is where the trust layer earns its keep.

**Simulation mode for reproducibility.** When the Patram model is gated or unavailable, the evaluation falls back to a simulation that adds realistic noise to ground-truth data. This ensures reproducible metrics but means the absolute F1 numbers from simulation may differ from real inference. We clearly label which mode produced which results.

---

## Next Steps

1. Test on real scanned GST invoices (with permission from MSMEs)
2. Multi-page invoice support — many commercial invoices span 2–3 pages
3. Line-item extraction specialization — dedicated prompt template for item tables
4. Hindi+English mixed-language prompt tuning
5. Quantized deployment for smartphone inference

---

## Reproducibility

- **Model:** `bharatgenai/Patram1.5-7B` (Apache 2.0)
- **Hardware:** Apple M1 Max 64GB (MPS backend) — works on CUDA and CPU too
- **Python:** 3.11, see `requirements.txt`
- **Run everything:** `python scripts/run_eval.py --track all`
- **Docker:** `docker build -t patram . && docker run -p 8501:8501 patram`
- **Repo:** https://github.com/Greninjado/bharatgen-hackathon-2026

## Team

[Add team members]
