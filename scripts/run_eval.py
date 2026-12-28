#!/usr/bin/env python3
"""
Master evaluation script — judges re-run this.
Uses real Patram if the weights are available, otherwise a labeled simulation.

All tracks are measured through the shared pipeline in src/eval/full_run.py,
so this script and the Streamlit Eval tab can never disagree.
"""
import sys, json, argparse, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

from src.synthetic import generate_test_corpus
from src.eval.full_run import run_full_evaluation, detect_hardware


def load_engine():
    """Try real Patram, fall back to labeled simulation."""
    try:
        from src.patram.engine import PatramEngine
        engine = PatramEngine()
        engine.load()
        log.info("Using REAL Patram 1.5-7B inference on " + detect_hardware())
        return engine, "real"
    except Exception as e:
        log.warning(f"Real Patram unavailable ({e}); using labeled simulation")
        from src.patram.simulated import simulate_patram_extraction
        return simulate_patram_extraction, "simulated"


def load_corpus(corpus_dir: str, n_docs: int) -> list:
    corpus_path = Path(corpus_dir)
    existing = sorted(corpus_path.glob("invoice_*.png")) if corpus_path.exists() else []
    if len(existing) < n_docs:
        log.info(f"Generating {n_docs} synthetic invoices...")
        return generate_test_corpus(n=n_docs, output_dir=corpus_dir)
    corpus = []
    for img_path in existing[:n_docs]:
        json_path = img_path.with_suffix(".json")
        if json_path.exists():
            data = json.loads(json_path.read_text())
            corpus.append({
                "id": img_path.stem,
                "image_path": str(img_path),
                "ground_truth_data": data,
            })
    log.info(f"Corpus ready: {len(corpus)} documents")
    return corpus


def _print_track(report, tid):
    score = report.tracks.get(tid)
    if not score:
        return
    print(f"\n{'=' * 50}")
    print(f"  {score.track_name} ({tid})")
    print(f"{'=' * 50}")
    for fn in ["evaluation_quality", "results", "patram_usage", "problem_impact", "demo_docs"]:
        print(f"    {fn:22s}: {getattr(score, fn):6.1f} / 25")
    print(f"    {'TOTAL':22s}: {score.total:6.1f} / 100")
    if score.details:
        print(f"    inputs: {json.dumps(score.details)}")


def main():
    parser = argparse.ArgumentParser(description="BharatGen — reproducible evaluation")
    parser.add_argument("--track", default="all", choices=["all", "1", "2", "3", "4"],
                        help="Which track to print (extraction is shared; 2 shows "
                             "the measured retrieval quality)")
    parser.add_argument("--docs", type=int, default=35, help="Number of test documents")
    parser.add_argument("--output", default="data", help="Output directory for reports")
    args = parser.parse_args()

    log.info("=" * 65)
    log.info("  BHARATGEN HACKATHON — EVALUATION RUN")
    log.info("=" * 65)

    corpus = load_corpus("data/synthetic", args.docs)
    engine, engine_type = load_engine()

    # The saved report always covers every track; --track filters printing.
    out = run_full_evaluation(corpus, engine, engine_type, output_dir=args.output)
    report = out["report"]

    track_ids = ["track1", "track2", "track3", "track4"] if args.track == "all" \
        else [f"track{args.track}"]
    for tid in track_ids:
        _print_track(report, tid)

    print(f"\n{'=' * 65}")
    print(f"  GRAND TOTAL (shown tracks): "
          f"{sum(report.tracks[t].total for t in report.tracks):.1f}")
    print(f"  Engine: {engine_type.upper()}  |  Hardware: {report.device}")
    print(f"  Reports written to {args.output}/")
    print(f"{'=' * 65}")
    log.info("Done.")


if __name__ == "__main__":
    main()
