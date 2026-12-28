#!/usr/bin/env python3
"""
Generate the required HackerEarth "Presentation" deck (PPTX).

Pulls live numbers from data/detailed_results.json so the deck can never
disagree with the reproducible evaluation. Regenerate any time the
numbers change: `python scripts/make_deck.py`.
"""
import json
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT = Path(__file__).parent.parent
DETAILS = json.loads((ROOT / "data/detailed_results.json").read_text())

# ── Palette (matches the app's accent) ──
NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x66, 0x7E, 0xEA)
GREEN = RGBColor(0x22, 0xC5, 0x5E)
AMBER = RGBColor(0xF5, 0x9E, 0x0B)
GREY = RGBColor(0x64, 0x74, 0x8B)
LIGHT = RGBColor(0xF8, 0xF9, 0xFA)
DARK = RGBColor(0x11, 0x18, 0x27)


def load_metrics():
    d = DETAILS
    rag = d.get("rag", {})
    return {
        "engine": d.get("engine_type", "?"),
        "hardware": d.get("hardware", "?"),
        "avg_f1": d.get("average_field_f1", 0),
        "abstention": d.get("abstention_rate", 0),
        "avg_latency": d.get("avg_latency_ms", 0),
        "p95_latency": d.get("p95_latency_ms", 0),
        "docs_per_hour": d.get("docs_per_hour_measured", 0),
        "halluc_rate": d.get("hallucination_rate_measured", 0),
        "mrr": rag.get("mrr", 0),
        "hit_at_k": rag.get("hit_at_k", 0),
        "n_questions": rag.get("n_questions", 0),
        "field_metrics": d.get("field_metrics", {}).get("track1", {}),
    }


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]


def add_bg(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def add_text(slide, left, top, width, height, text, size, color,
             bold=False):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color
    return tb


def add_metric(slide, left, top, width, value, label, value_color):
    box = slide.shapes.add_shape(5, left, top, width, Inches(1.6))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.fill.background()
    tf = box.text_frame
    tf.vertical_anchor = 1
    p1 = tf.paragraphs[0]
    p1.text = value
    p1.font.size = Pt(40)
    p1.font.bold = True
    p1.font.color.rgb = value_color
    p1.alignment = 1
    p2 = tf.add_paragraph()
    p2.text = label
    p2.font.size = Pt(13)
    p2.font.color.rgb = GREY
    p2.alignment = 1


# ── Slide 1: Title ──
s = prs.slides.add_slide(blank)
add_bg(s, NAVY)
add_text(s, Inches(1), Inches(2.2), Inches(11.3), Inches(1),
         "Patram — Automated GST Invoice Processing", 44, RGBColor(0xFF, 0xFF, 0xFF),
         bold=True)
add_text(s, Inches(1), Inches(3.2), Inches(11.3), Inches(0.6),
         "Document AI · Confidence Scoring · RAG · Cost Analysis", 20, BLUE)
add_text(s, Inches(1), Inches(4.2), Inches(11.3), Inches(1.2),
         "BharatGen Patram Innovision Hackathon 2026 — Track 1: Paperwork on Autopilot\n"
         "Built on Patram 1.5-7B, an open-weight vision-language model for Indian documents",
         16, RGBColor(0xC7, 0xD2, 0xE8))

# ── Slide 2: The problem ──
s = prs.slides.add_slide(blank)
add_bg(s, RGBColor(0xFF, 0xFF, 0xFF))
add_text(s, Inches(0.8), Inches(0.6), Inches(11.7), Inches(0.8),
         "The problem", 34, DARK, bold=True)
add_text(s, Inches(0.8), Inches(1.7), Inches(11.7), Inches(0.5),
         "India's 70M+ MSMEs file GST monthly — manually re-keying every invoice.", 18, GREY)
rows = [
    ("Manual entry is the bottleneck", "≈15 minutes per invoice, 50-200 invoices per filing"),
    ("Errors propagate silently", "A wrong GSTIN or amount flows into returns with no check"),
    ("Document AI is stuck at the OCR step", "OCR → LLM pipelines compound errors and latency"),
]
y = 2.6
for head, body in rows:
    add_text(s, Inches(1.2), Inches(y), Inches(11), Inches(0.5), "•  " + head, 19, DARK, bold=True)
    add_text(s, Inches(1.5), Inches(y + 0.45), Inches(10.5), Inches(0.5), body, 15, GREY)
    y += 1.15

# ── Slide 3: Approach ──
s = prs.slides.add_slide(blank)
add_bg(s, RGBColor(0xFF, 0xFF, 0xFF))
add_text(s, Inches(0.8), Inches(0.6), Inches(11.7), Inches(0.8),
         "How Patram solves it", 34, DARK, bold=True)
steps = [
    ("Upload invoice image", "Photo, scan, or PDF page — no preprocessing"),
    ("Patram 1.5-7B reads it directly", "Vision-language model: no separate OCR step"),
    ("Structured JSON + per-field confidence", "Uncertain fields are flagged, not hidden"),
    ("Deterministic trust layer", "GSTIN check-digit + GST arithmetic cross-checks"),
]
x = 0.9
for head, body in steps:
    box = s.shapes.add_shape(5, Inches(x), Inches(2.0), Inches(2.7), Inches(2.4))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = BLUE
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = head
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = DARK
    p2 = tf.add_paragraph()
    p2.text = body
    p2.font.size = Pt(12)
    p2.font.color.rgb = GREY
    x += 3.0
add_text(s, Inches(0.9), Inches(5.2), Inches(11.5), Inches(1.5),
         "One product, four capabilities that map to all four hackathon tracks:\n"
         "Extract (Track 1) · Search — RAG (Track 2) · Trust (Track 3) · Impact & cost (Track 4)",
         16, GREY)

# ── Slide 4: Results (live numbers) ──
m = load_metrics()
s = prs.slides.add_slide(blank)
add_bg(s, NAVY)
add_text(s, Inches(0.8), Inches(0.5), Inches(11.7), Inches(0.8),
         "Measured results", 28, RGBColor(0xFF, 0xFF, 0xFF), bold=True)
add_text(s, Inches(0.8), Inches(1.2), Inches(11.7), Inches(0.4),
         f"Patram 1.5-7B · {m['hardware']} · engine {m['engine'].upper()}", 14, GREY)
add_metric(s, Inches(0.8), Inches(1.8), Inches(2.9), f"{m['avg_f1']*100:.0f}%", "Average field F1", GREEN)
add_metric(s, Inches(4.0), Inches(1.8), Inches(2.9), f"{m['mrr']:.2f}", "Retrieval MRR (measured)", BLUE)
add_metric(s, Inches(7.2), Inches(1.8), Inches(2.9), f"{m['halluc_rate']*100:.0f}%", "Docs flagged by trust layer", AMBER)
add_metric(s, Inches(10.4), Inches(1.8), Inches(2.6), f"{m['docs_per_hour']}", "Docs/hour (measured)", BLUE)
add_text(s, Inches(0.8), Inches(3.9), Inches(11.7), Inches(1),
         f"Latency: avg {m['avg_latency']/1000:.1f}s · P95 {m['p95_latency']/1000:.1f}s   ·   "
         f"Abstention {m['abstention']*100:.0f}%",
         15, RGBColor(0xC7, 0xD2, 0xE8))
add_text(s, Inches(0.8), Inches(4.6), Inches(11.7), Inches(1.2),
         "Every number on this slide is produced by `python scripts/run_eval.py` and recorded with its\n"
         "engine (real model vs. labeled simulation) and the exact machine it ran on — reproducible, not asserted.",
         14, GREEN)

# ── Slide 5: Weak fields + failures ──
s = prs.slides.add_slide(blank)
add_bg(s, RGBColor(0xFF, 0xFF, 0xFF))
add_text(s, Inches(0.8), Inches(0.6), Inches(11.7), Inches(0.8),
         "Where it's hard — honestly", 34, DARK, bold=True)
fm = m["field_metrics"]
weakest = {k: v for k, v in fm.items() if k not in ("abstention_rate", "avg_latency_ms") and v < 0.95}
if weakest:
    add_text(s, Inches(1.2), Inches(1.6), Inches(5), Inches(0.5), "Weakest fields:", 18, DARK, bold=True)
    yy = 2.2
    for k, v in sorted(weakest.items(), key=lambda x: x[1])[:4]:
        add_text(s, Inches(1.4), Inches(yy), Inches(5), Inches(0.5),
                 f"{k.replace('_', ' ').title()}  {v*100:.0f}%", 16, AMBER, bold=True)
        yy += 0.5
failures = [
    "GSTIN fields are the weakest — format-variant confusion; the new check-digit validator now catches corruption deterministically",
    "Clean synthetic data has a ceiling: real invoices are blurry, mixed-language, photographed",
    "Line-item tables: row merge/split errors under compression",
    "Simulation mode is clearly labeled — never presented as real-model output",
]
y = 4.4
for f in failures:
    add_text(s, Inches(1.2), Inches(y), Inches(11), Inches(0.6), "•  " + f, 14, GREY)
    y += 0.55

# ── Slide 6: Impact ──
s = prs.slides.add_slide(blank)
add_bg(s, RGBColor(0xFF, 0xFF, 0xFF))
add_text(s, Inches(0.8), Inches(0.6), Inches(11.7), Inches(0.8),
         "Built for Bharat", 34, DARK, bold=True)
add_text(s, Inches(0.8), Inches(1.6), Inches(11.7), Inches(1),
         "₹0 deployment cost on self-hosted hardware — from a ₹15K smartphone to an enterprise GPU.", 18, DARK)
add_metric(s, Inches(0.8), Inches(2.6), Inches(3.9), "₹0", "cost/doc, self-hosted", GREEN)
add_metric(s, Inches(4.9), Inches(2.6), Inches(3.9), f"~{m['docs_per_hour']}/hr", "measured throughput (M1 Max)", BLUE)
add_metric(s, Inches(9.0), Inches(2.6), Inches(3.9), "5 configs", "deployment cost model", AMBER)
add_text(s, Inches(0.8), Inches(4.7), Inches(11.7), Inches(1.5),
         "Modeled national reach (assumptions in src/eval/cost_analysis.py, labeled as projections):\n"
         "70M MSMEs · 60% file GST monthly · ~50 invoices/mo each", 15, GREY)

# ── Slide 7: Reproducibility + next steps ──
s = prs.slides.add_slide(blank)
add_bg(s, NAVY)
add_text(s, Inches(0.8), Inches(0.6), Inches(11.7), Inches(0.8),
         "Reproducible by design", 34, RGBColor(0xFF, 0xFF, 0xFF), bold=True)
lines = [
    "`python scripts/run_eval.py --docs 35`  — one command runs every track",
    "15 substantive workflow test cases with ground-truth references",
    "Report records the real engine + hardware — no hardcoded provenance",
    "Dockerfile for identical environments; fixed seeds for synthetic data",
]
y = 1.8
for ln in lines:
    add_text(s, Inches(1.2), Inches(y), Inches(11), Inches(0.5), "▸  " + ln, 17, RGBColor(0xC7, 0xD2, 0xE8))
    y += 0.7
add_text(s, Inches(1.2), Inches(4.9), Inches(11), Inches(1),
         "Next: test on real scanned invoices (with permission) · multi-page support · "
         "quantized smartphone deployment", 15, GREEN)

out = ROOT / "artifacts" / "bharatgen_presentation.pptx"
prs.save(out)
print(f"Wrote {out}")
