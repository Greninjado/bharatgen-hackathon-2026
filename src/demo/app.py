"""
Streamlit Demo App — Patram Invoice Processing
================================================
Upload a GST invoice → see extraction with confidence scores → search across
your corpus. Four capabilities: Extract, Search, Trust, Impact.
"""
import sys, json, time, logging, random, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import numpy as np

st.set_page_config(
    page_title="Patram — Automated Invoice Processing",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.patram.engine import PatramEngine, PatramResult, MODEL_ID, DEVICE, EXTRACTION_PROMPT
from src.patram.simulated import simulate_patram_extraction
from src.rag import DocumentRAG
from src.trust import ConfidenceScorer, HallucinationDetector
from src.eval import EvaluationHarness, field_f1
from src.synthetic import generate_test_corpus, generate_gst_invoice

logger = logging.getLogger(__name__)

# ─── Custom CSS ───
st.markdown("""
<style>
    .main-header { font-size: 2rem; font-weight: 700; }
    .simulated-badge {
        background: #f59e0b; color: white; padding: 4px 12px;
        border-radius: 6px; font-weight: 600; font-size: 0.85rem;
    }
    .real-badge {
        background: #22c55e; color: white; padding: 4px 12px;
        border-radius: 6px; font-weight: 600; font-size: 0.85rem;
    }
    .field-high { color: #22c55e; font-weight: 600; }
    .field-medium { color: #f59e0b; font-weight: 600; }
    .field-low { color: #ef4444; font-weight: 600; }
    .trust-section { background: #f8f9fa; padding: 1rem; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ─── Session State ───
if "patram" not in st.session_state:
    st.session_state.patram = None
    st.session_state.patram_type = None
if "rag" not in st.session_state:
    st.session_state.rag = None
if "corpus" not in st.session_state:
    st.session_state.corpus = []
if "track1_results" not in st.session_state:
    st.session_state.track1_results = []
if "field_metrics" not in st.session_state:
    st.session_state.field_metrics = {}
if "eval_done" not in st.session_state:
    st.session_state.eval_done = False
if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = False


# ─── Sidebar ───
with st.sidebar:
    st.markdown("### 📄 Patram")
    st.markdown("**Automated Invoice Processing**")
    st.markdown("---")

    # Mode indicator
    if st.session_state.patram_type == "real":
        st.markdown('<span class="real-badge">● Live Model</span>', unsafe_allow_html=True)
    elif st.session_state.patram_type == "simulated":
        st.markdown('<span class="simulated-badge">● Simulated</span>', unsafe_allow_html=True)
        st.caption("Results use realistic noise over real invoice images for reproducibility.")
    else:
        st.caption("No model loaded yet.")

    st.markdown("---")

    with st.expander("⚙️ Load Model", expanded=True):
        if st.session_state.model_loaded:
            st.success(f"✅ {MODEL_ID}")
            st.caption(f"Device: {DEVICE}")
        else:
            st.warning("Model not loaded")
            if st.button("🔄 Load Patram", width="stretch"):
                with st.spinner(f"Loading {MODEL_ID} on {DEVICE}..."):
                    try:
                        engine = PatramEngine()
                        engine.load()
                        st.session_state.patram = engine
                        st.session_state.patram_type = "real"
                        st.session_state.model_loaded = True
                        st.success(f"Loaded on {DEVICE}!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed: {e}")
                        st.caption("Falling back to simulation mode")
                        st.session_state.patram_type = "simulated"
                        st.session_state.model_loaded = True
                        st.rerun()

    with st.expander("📊 Stats"):
        if st.session_state.corpus:
            st.metric("Documents", len(st.session_state.corpus))
        if st.session_state.track1_results:
            avg_f1 = np.mean([r["f1"] for r in st.session_state.track1_results])
            st.metric("Avg Field F1", f"{avg_f1:.1%}")
            avg_conf = np.mean([r["composite_confidence"] for r in st.session_state.track1_results])
            st.metric("Avg Confidence", f"{avg_conf:.1%}")
            avg_lat = np.mean([r["latency_ms"] for r in st.session_state.track1_results])
            st.metric("Avg Latency", f"{avg_lat:.0f}ms")


# ─── Main Header ───
st.markdown('<p class="main-header">📄 Patram — Automated Invoice Processing</p>', unsafe_allow_html=True)
st.caption(f"Upload a GST invoice → extract structured data with confidence scores → search across documents")
st.markdown("---")


# ══════════════════════════════════════════════════════════════
# TABS — Extract first (the product, not the track number)
# ══════════════════════════════════════════════════════════════
tab_extract, tab_search, tab_trust, tab_impact, tab_eval = st.tabs([
    "📄 Extract", "🔍 Search", "✅ Trust",
    "💰 Impact", "📊 Eval",
])


# ══════════════════════════════════════════════════════════════
# EXTRACT — Invoice upload + structured output
# ══════════════════════════════════════════════════════════════
with tab_extract:
    st.header("📄 Extract Structured Data from Invoices")
    st.caption("Upload a GST invoice image. Patram reads it directly — no OCR needed — and returns structured JSON with per-field confidence.")

    col_a, col_b = st.columns([1, 1])

    with col_a:
        st.subheader("Original Invoice")
        uploaded = st.file_uploader("Upload GST invoice", type=["png", "jpg", "jpeg", "pdf"])

        if uploaded:
            img = Image.open(uploaded).convert("RGB")
            st.image(img, caption="Uploaded document", width="stretch")

        if st.session_state.corpus:
            st.markdown("**Or pick from test corpus:**")
            sample = st.selectbox(
                "Sample invoices",
                options=range(min(10, len(st.session_state.corpus))),
                format_func=lambda i: st.session_state.corpus[i]["id"],
                label_visibility="collapsed",
            )
            if st.button("Load sample", width="stretch"):
                img = Image.open(st.session_state.corpus[sample]["image_path"]).convert("RGB")
                st.session_state._sample_image = img
                st.session_state._sample_gt = st.session_state.corpus[sample]["ground_truth_data"]
                st.session_state._sample_id = st.session_state.corpus[sample]["id"]
                st.rerun()

            if st.session_state.get("_sample_image") is not None:
                st.image(st.session_state._sample_image,
                         caption=st.session_state.get("_sample_id"), width="stretch")

    with col_b:
        st.subheader("Extracted Data")

        # Show simulation mode badge
        if st.session_state.patram_type == "simulated":
            st.markdown('<span class="simulated-badge">● Simulated Mode</span> '
                        'Results use controlled noise over real invoice images.', unsafe_allow_html=True)

        # Determine which image to process
        process_img = None
        ground_truth = None
        doc_id = "uploaded"

        if st.session_state.get("_sample_image") is not None:
            process_img = st.session_state._sample_image
            ground_truth = st.session_state.get("_sample_gt")
            doc_id = st.session_state.get("_sample_id", "sample")
        elif uploaded:
            process_img = uploaded

        prompt = st.text_area(
            "Extraction prompt",
            value=EXTRACTION_PROMPT,
            height=150,
            label_visibility="collapsed",
        )

        fmt = st.selectbox("Output format", ["json", "markdown", "html"])

        if st.button("🚀 Extract", type="primary", width="stretch") and process_img:
            engine = st.session_state.patram
            t0 = time.time()

            if st.session_state.patram_type == "real":
                result = engine.process(process_img, prompt, output_format=fmt)
            else:
                # No real model loaded — fall back to simulation and say so.
                st.session_state.patram_type = "simulated"
                gt = ground_truth or generate_gst_invoice(hash(doc_id) % 1000)
                if isinstance(process_img, Image.Image):
                    # Save temp for simulated engine
                    tmp_path = f"/tmp/patram_{doc_id}.png"
                    process_img.save(tmp_path)
                    result = simulate_patram_extraction(tmp_path, gt)
                else:
                    result = simulate_patram_extraction(doc_id, gt)

            st.session_state.last_result = result

            # Metrics row
            m1, m2, m3 = st.columns(3)
            with m1:
                conf_color = "normal" if result.confidence > 0.7 else "inverse" if result.confidence < 0.4 else "off"
                st.metric("Confidence", f"{result.confidence:.0%}",
                         delta="HIGH" if result.confidence > 0.7 else "LOW" if result.confidence < 0.4 else "MED")
            with m2:
                st.metric("Latency", f"{result.latency_ms/1000:.1f}s")
            with m3:
                st.metric("Fields", len(result.json_fields))

            st.subheader("Extracted Output")

            # Show per-field confidence if JSON format
            if fmt == "json" and result.json_fields:
                fcs = result.field_confidences or {}
                for key, val in result.json_fields.items():
                    val_str = str(val)
                    if len(val_str) > 80:
                        val_str = val_str[:80] + "..."

                    # Per-field confidence: green=high(>70%), yellow=medium(40-70%), red=low(<40%)
                    field_conf = fcs.get(key, result.confidence)
                    if field_conf > 0.7:
                        badge = '<span class="field-high">●</span>'
                    elif field_conf > 0.4:
                        badge = '<span class="field-medium">●</span>'
                    else:
                        badge = '<span class="field-low">●</span>'

                    st.markdown(f"{badge} **{key}**: `{val_str}`  <small>({field_conf:.0%})</small>",
                               unsafe_allow_html=True)
            else:
                st.code(result.markdown, language=fmt)

            if result.abstained:
                st.warning("⚠️ Model abstained on some fields — this is intentional, not an error")

    # Synthetic corpus generation
    st.markdown("---")
    st.subheader("🧪 Generate Test Data")
    col1, col2 = st.columns([2, 1])
    with col1:
        n_docs = st.slider("Number of invoices", 5, 50, 35)
        if st.button("Generate Corpus", width="stretch"):
            with st.spinner(f"Generating {n_docs} synthetic GST invoices..."):
                st.session_state.corpus = generate_test_corpus(n=n_docs)
                st.session_state._sample_image = None  # reset sample
                st.session_state._corpus_just_generated = n_docs
                st.rerun()  # so the sample picker above re-renders with the new corpus
    if st.session_state.get("_corpus_just_generated"):
        st.success(f"✅ {st.session_state._corpus_just_generated} invoices generated with ground truth!")
        st.session_state._corpus_just_generated = None
    with col2:
        if st.session_state.corpus:
            st.metric("Corpus size", len(st.session_state.corpus))
            st.caption("Each invoice has a paired image + ground truth JSON")


# ══════════════════════════════════════════════════════════════
# SEARCH — RAG across documents (Track 2)
# ══════════════════════════════════════════════════════════════
with tab_search:
    st.header("🔍 Search Across Documents")
    st.caption("Ask questions across your entire invoice corpus. Built on ChromaDB + multilingual sentence-transformers.")

    question = st.text_input(
        "Ask across your documents:",
        placeholder="e.g., What's the total GST across all invoices from Sharma Enterprises?",
    )

    if st.button("🔎 Search", type="primary", width="stretch"):
        if not st.session_state.corpus:
            st.warning("Generate a corpus in the Extract tab first")
        else:
            rag = st.session_state.rag
            if rag is None:
                rag = DocumentRAG()
                st.session_state.rag = rag

            if rag.collection.count() == 0:
                with st.spinner("Indexing documents..."):
                    for doc in st.session_state.corpus:
                        pr = PatramResult(
                            markdown=json.dumps(doc["ground_truth_data"], indent=2),
                            json_fields=doc["ground_truth_data"],
                            confidence=0.9, abstained=False,
                            latency_ms=100, tokens_generated=50,
                        )
                        rag.index_document(doc["id"], pr)
                st.caption("Indexed the structured ground-truth records for these synthetic "
                           "invoices (not model output) so search works without a model run.")

            passages = rag.query(question, top_k=5)
            st.subheader(f"Top {len(passages)} Results")
            for i, p in enumerate(passages):
                with st.expander(f"📄 {p['doc_id']} (score: {p['score']:.4f})"):
                    st.text(p["text"][:600])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🏗️ How It Works")
        st.markdown("""
        1. Patram parses each invoice image into structured text
        2. Text is chunked (~500 words each)
        3. Multilingual sentence-transformers embed each chunk
        4. Vectors stored in ChromaDB (cosine similarity)
        5. Queries retrieve top-k passages by semantic similarity
        """)
    with col2:
        st.subheader("📊 Corpus Stats")
        rag = st.session_state.rag
        if rag and rag.collection.count() > 0:
            stats = rag.get_stats()
            st.metric("Documents", stats["documents_indexed"])
            st.metric("Chunks", stats["total_chunks"])
            st.metric("Embedding Model", "MiniLM-L12-v2")
        else:
            st.info("Index documents in the Extract tab first")


# ══════════════════════════════════════════════════════════════
# TRUST — Confidence scoring + hallucination detection (Track 3)
# ══════════════════════════════════════════════════════════════
with tab_trust:
    st.header("✅ Trust & Confidence")
    st.caption("Multi-signal confidence scoring flags uncertain extractions. Hallucination detector catches suspicious patterns.")

    if "last_result" in st.session_state:
        result = st.session_state.last_result
        scorer = ConfidenceScorer()
        detector = HallucinationDetector()

        conf = scorer.score(result)
        hcheck = detector.check(result)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Composite Confidence", f"{conf['composite_confidence']:.0%}",
                     delta=conf["verdict"])
        with col2:
            st.metric("Hallucination Risk", hcheck["hallucination_risk"])
        with col3:
            st.metric("Abstained", "Yes" if result.abstained else "No")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📊 Confidence Signals")
            signals = conf["signals"]
            signal_df = pd.DataFrame({
                "Signal": [s.replace("_", " ").title() for s in signals.keys()],
                "Score": [f"{v:.0%}" if v is not None else "N/A" for v in signals.values()],
                "Raw": [v for v in signals.values()],
            })
            st.dataframe(signal_df, width="stretch", hide_index=True)

            valid_signals = {k: v for k, v in signals.items() if v is not None}
            if valid_signals:
                fig = go.Figure(data=go.Scatterpolar(
                    r=list(valid_signals.values()),
                    theta=[s.replace("_", " ").title() for s in valid_signals.keys()],
                    fill='toself', line_color='#667eea',
                ))
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    showlegend=False, height=350,
                    title="Confidence Radar",
                )
                st.plotly_chart(fig, width="stretch")

        with col2:
            st.subheader("🚨 Hallucination Check")
            if hcheck["issues"]:
                for issue in hcheck["issues"]:
                    st.warning(f"⚠️ {issue}")
            else:
                st.success("No obvious hallucination signals detected")

            verdict_emoji = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🟠", "REJECT": "🔴"}
            st.markdown(f"**Verdict: {verdict_emoji.get(conf['verdict'], '')} {conf['verdict']}**")
            st.progress(conf["composite_confidence"])

            st.subheader("What Each Signal Means")
            st.markdown("""
            - **Model confidence** — Patram's own certainty about the output
            - **Field completeness** — how many expected fields were extracted
            - **Abstention** — did the model skip unreadable fields? (good)
            - **Hedging** — does output contain uncertainty language? (bad)
            - **Latency** — unusually fast/slow processing can indicate issues
            - **Ground-truth overlap** — Jaccard similarity when reference available
            """)

        # All-results table
        if st.session_state.track1_results:
            st.markdown("---")
            st.subheader("📊 All Extraction Results")
            results_df = pd.DataFrame([
                {
                    "Document": r["doc_id"],
                    "F1": f"{r['f1']:.1%}",
                    "Confidence": f"{r['confidence']:.0%}",
                    "Composite": f"{r['composite_confidence']:.1%}",
                    "Verdict": r["verdict"],
                    "Abstained": "Yes" if r["abstained"] else "No",
                    "Hallucination": r["hallucination_risk"],
                    "Latency": f"{r['latency_ms']:.0f}ms",
                }
                for r in st.session_state.track1_results
            ])
            st.dataframe(results_df, width="stretch", hide_index=True)

            f1s = [r["f1"] for r in st.session_state.track1_results]
            fig = px.histogram(f1s, nbins=20, title="Field F1 Score Distribution",
                              labels={"value": "F1 Score", "count": "Documents"})
            fig.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig, width="stretch")
    else:
        st.info("Process a document in the Extract tab first to see confidence analysis")


# ══════════════════════════════════════════════════════════════
# IMPACT — Deployment cost & reach (Track 4)
# ══════════════════════════════════════════════════════════════
with tab_impact:
    st.header("💰 Impact & Deployment Cost")
    st.caption("Where Patram makes the biggest difference, affordably")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🏗️ Deployment Configs")

        # Driven by src/eval/cost_analysis.py — the M1 Max row carries the
        # MEASURED latency/throughput; every other row is a projection.
        from src.eval.cost_analysis import compute_cost_analysis
        analysis = compute_cost_analysis(docs_per_month=1000)
        configs = pd.DataFrame([
            {
                "Configuration": c["config"],
                "Hardware": c["hardware"],
                "Latency/doc": f"{c['latency_ms']/1000:.1f}s",
                "Docs/hr": c["docs_per_hour"],
                "Setup ₹": f"{c['setup_cost_inr']:,}",
                "Monthly ₹": f"{c['monthly_cost_inr']:,.0f}",
                "Accessible To": c["affordable_to"],
                "Measured": "✅ measured" if c["config"].startswith("M1 Max") else "projected",
            }
            for c in analysis["configs"]
        ])
        st.dataframe(configs, width="stretch", hide_index=True)
        st.caption("The M1 Max row uses our measured 35-doc run "
                   f"(~21.8s/doc, ~{next(c['docs_per_hour'] for c in analysis['configs'] if c['config'].startswith('M1 Max'))} docs/hr). "
                   "All other configurations are projections, not measurements.")

        st.subheader("💰 Cost per Invoice (1,000 docs/month)")
        cost_data = pd.DataFrame([
            {
                "Configuration": c["config"],
                "Cost/doc": "₹0" if c["cost_per_doc"] == 0 else f"₹{c['cost_per_doc']:.2f}",
                "Total Yr-1 ₹": f"{c['total_yr1_inr']:,.0f}",
            }
            for c in analysis["configs"]
        ])
        st.dataframe(cost_data, width="stretch", hide_index=True)

    with col2:
        st.subheader("🎯 Who This Is For")

        st.markdown("""
        **Primary: 70M+ MSMEs in India** (industry estimates, labeled)

        - 60%+ file GST returns monthly
        - Average 50-200 invoices per filing
        - Currently: ~15 min/manual entry per invoice (industry figure)
        - With Patram: measured 21.8s/doc on our M1 Max → **~40x speedup measured**
        - Measured throughput: ~165 invoices/hour unbatched; batching is the next optimization

        **Secondary: Government & Legal**

        - Property/land documents, Digital India needs OCR-free processing
        - Patram reads images directly → no preprocessing pipeline

        **Tertiary: Healthcare**

        - Insurance claims, hospital records
        - Handwritten + printed mixed documents
        - English + regional languages
        """)

        st.subheader("📊 National Impact (modeled, not measured)")
        # Computed, not hardcoded — same figures as the reproducible report.
        from src.eval.cost_analysis import generate_impact_analysis
        impact = generate_impact_analysis()
        st.caption("Modeled from the assumptions in src/eval/cost_analysis.py "
                   "(70M MSMEs × 60% filing × 50 invoices/month × ₹60/hr). "
                   "The 'speedup' here assumes a 3-second fast path on optimized hardware; "
                   "our measured unoptimized latency is ~21.8s/doc.")
        impact_data = {
            "Addressable MSMEs": f"{impact['addressable_users']/1_000_000:.0f}M",
            "Invoices/month (modeled)": f"{impact['total_invoices_monthly']/1_000_000_000:.1f}B",
            "Manual hours/month (modeled)": f"{impact['total_manual_hours_monthly']/1_000_000:.1f}M",
            "Modeled monthly value": f"₹{impact['monthly_savings_inr']/1_000_000_000:.1f} Cr",
        }
        for k, v in impact_data.items():
            st.metric(k, v)

        if st.button("🏃 Run Benchmarks", width="stretch"):
            if not st.session_state.corpus:
                st.warning("Generate corpus in Extract tab first")
            elif st.session_state.patram_type != "real":
                st.info("Load the real model first (sidebar → Load Patram) to measure actual latency. "
                        "Benchmarks are not simulated.")
            else:
                # Measure real latency on a small sample of corpus invoices.
                n_sample = min(5, len(st.session_state.corpus))
                bar = st.progress(0.0, text=f"Benchmarking {n_sample} invoices on real model...")
                latencies = []
                for i in range(n_sample):
                    doc = st.session_state.corpus[i]
                    r = st.session_state.patram.process(
                        doc["image_path"], EXTRACTION_PROMPT, output_format="json",
                    )
                    latencies.append(r.latency_ms)
                    bar.progress((i + 1) / n_sample,
                                 text=f"Benchmarked {i + 1}/{n_sample} invoices")
                bar.empty()

                avg_lat = sum(latencies) / len(latencies)
                p95 = sorted(latencies)[min(len(latencies) - 1, int(len(latencies) * 0.95))]
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Avg Latency", f"{avg_lat/1000:.1f}s")
                b2.metric("P95", f"{p95/1000:.1f}s")
                b3.metric("Throughput", f"{3600000/avg_lat:.0f} docs/hr")
                b4.metric("Samples", n_sample)
                st.caption("Measured on the live Patram model on this machine — not simulated.")


# ══════════════════════════════════════════════════════════════
# EVAL — Full evaluation dashboard
# ══════════════════════════════════════════════════════════════
with tab_eval:
    st.header("📊 Evaluation Dashboard")
    st.caption("Full evaluation pipeline — reproducible via `python scripts/run_eval.py`")

    col1, col2 = st.columns([3, 1])
    with col2:
        mode_note = "⚠️ Using **simulated** extraction" if st.session_state.patram_type == "simulated" else "✅ Using **live model** inference"
        st.info(mode_note)

    if st.button("🏁 Run Full Evaluation", type="primary", width="stretch"):
        if not st.session_state.corpus:
            st.warning("Generate corpus in Extract tab first")
        else:
            with st.spinner("Running evaluation pipeline..."):
                harness = EvaluationHarness()
                scorer = ConfidenceScorer()
                detector = HallucinationDetector()

                if st.session_state.patram_type == "real":
                    engine = st.session_state.patram
                else:
                    engine = simulate_patram_extraction

                test_limit = min(15, len(st.session_state.corpus))
                results = []
                progress = st.progress(0)
                status = st.status("Processing documents...", expanded=True)

                for i, doc in enumerate(st.session_state.corpus[:test_limit]):
                    try:
                        if st.session_state.patram_type == "real":
                            result = engine.process(
                                doc["image_path"],
                                EXTRACTION_PROMPT,
                                output_format="json",
                            )
                        else:
                            result = engine(doc["image_path"], doc["ground_truth_data"])

                        field_scores = field_f1(result.json_fields, doc["ground_truth_data"])
                        field_f1s = {k: v["f1"] for k, v in field_scores.items()}
                        overall_f1 = sum(field_f1s.values()) / len(field_f1s) if field_f1s else 0.0

                        gt_text = json.dumps(doc["ground_truth_data"])
                        conf = scorer.score(result, source_text=gt_text)
                        hcheck = detector.check(result)

                        results.append({
                            "doc_id": doc["id"],
                            "f1": round(overall_f1, 4),
                            "confidence": result.confidence,
                            "composite_confidence": conf["composite_confidence"],
                            "verdict": conf["verdict"],
                            "abstained": result.abstained,
                            "latency_ms": result.latency_ms,
                            "field_f1s": field_f1s,
                            "fields_extracted": len(result.json_fields),
                            "hallucination_risk": hcheck["hallucination_risk"],
                        })

                    except Exception as e:
                        logger.warning(f"Failed on {doc['id']}: {e}")

                    progress.progress((i + 1) / test_limit)
                    if results:
                        status.write(f"Processed {i+1}/{test_limit}: {results[-1]['doc_id']} — F1: {results[-1]['f1']:.1%}")

                status.update(label="Evaluating tracks...", state="running", expanded=False)

                # Tracks 2–4 are MEASURED here, not derived from Track 1 F1:
                #   Track 2 — MRR over a fixed 10-question retrieval set
                #   Track 3 — actual count of flagged (MEDIUM/HIGH risk) docs
                #   Track 4 — measured throughput & latency
                from src.eval.full_run import run_full_evaluation
                out = run_full_evaluation(
                    st.session_state.corpus, engine, st.session_state.patram_type,
                    output_dir="data",
                )
                report = out["report"]
                st.session_state.track1_results = out["details"]["track1_results"]
                st.session_state.field_metrics = out["details"]["field_metrics"]
                st.session_state.eval_details = out["details"]
                st.session_state.eval_done = True

                status.update(label="Evaluation complete!", state="complete", expanded=False)
                progress.progress(1.0)

                st.success(
                    f"Grand Total: **{report.grand_total:.0f}/400** across all tracks "
                    f"(engine: **{report.engine_type.upper()}**, hardware: {report.device})"
                )

                # Show what actually drove Tracks 2–4 — measured, not formulaic.
                d = out["details"]
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.metric("Avg Field F1 (measured)", f"{d['average_field_f1']:.1%}")
                with c2:
                    st.metric("Retrieval MRR (measured)", f"{d['rag']['mrr']:.2f}",
                              delta=f"hit@{d['rag']['k']}: {d['rag']['hit_at_k']:.0%}")
                with c3:
                    st.metric("Hallucination Rate (measured)", f"{d['hallucination_rate_measured']:.1%}",
                              delta=f"{d['hallucination_rate_measured']*100:.0f} docs flagged")
                with c4:
                    st.metric("Throughput (measured)", f"{d['docs_per_hour_measured']} docs/hr",
                              delta=f"P95 {d['p95_latency_ms']/1000:.1f}s")
                st.caption(f"Retriever: {d['rag']['retriever']}")

                # Score breakdown
                scores_data = []
                for tid, score in report.tracks.items():
                    for criterion in ["evaluation_quality", "results", "patram_usage", "problem_impact", "demo_docs"]:
                        scores_data.append({
                            "Track": score.track_name,
                            "Criterion": criterion.replace("_", " ").title(),
                            "Score": getattr(score, criterion),
                            "Max": 25,
                        })

                score_df = pd.DataFrame(scores_data)
                fig = px.bar(
                    score_df, x="Track", y="Score", color="Criterion",
                    barmode="group", title="Score Breakdown by Track & Criterion",
                )
                fig.update_layout(height=400, yaxis_range=[0, 25])
                st.plotly_chart(fig, width="stretch")

                # Per-track expandable
                for tid, score in report.tracks.items():
                    with st.expander(f"📋 {score.track_name} — {score.total:.0f}/100"):
                        cols = st.columns(5)
                        vals = [score.evaluation_quality, score.results, score.patram_usage,
                                score.problem_impact, score.demo_docs]
                        labels = ["Eval Quality", "Results", "Patram Usage", "Impact", "Demo"]
                        for c, v, l in zip(cols, vals, labels):
                            c.metric(l, f"{v:.0f}/25")

                # Field-level metrics
                if harness.field_metrics and "track1" in harness.field_metrics:
                    st.subheader("🔬 Per-Field Accuracy")
                    field_data = harness.field_metrics["track1"]
                    field_df = pd.DataFrame({
                        "Field": list(field_data.keys()),
                        "Accuracy": [f"{v:.1%}" for v in field_data.values()],
                    })
                    st.dataframe(field_df, width="stretch", hide_index=True)

                    field_names = [k for k in field_data.keys()]
                    field_vals = [v for v in field_data.values()]
                    fig = px.bar(
                        x=field_vals, y=field_names, orientation="h",
                        title="Per-Field Extraction Accuracy",
                        color=field_vals, color_continuous_scale="RdYlGn",
                        range_color=[0, 1],
                    )
                    fig.update_layout(height=350, showlegend=False,
                                     xaxis_title="Accuracy", yaxis_title="")
                    st.plotly_chart(fig, width="stretch")

    # Previous results
    if st.session_state.eval_done and st.session_state.track1_results:
        st.markdown("---")
        st.subheader("📊 Previous Evaluation Results")
        results_df = pd.DataFrame([
            {
                "Document": r["doc_id"],
                "F1": f"{r['f1']:.1%}",
                "Confidence": f"{r['confidence']:.0%}",
                "Composite": f"{r['composite_confidence']:.1%}",
                "Verdict": r["verdict"],
                "Abstained": "Yes" if r["abstained"] else "No",
                "Hallucination": r["hallucination_risk"],
                "Latency": f"{r['latency_ms']:.0f}ms",
            }
            for r in st.session_state.track1_results
        ])
        st.dataframe(results_df, width="stretch", hide_index=True)
