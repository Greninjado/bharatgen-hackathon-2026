"""Evaluation tests — verify reproducibility and baseline correctness."""
import json, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.synthetic import generate_gst_invoice, generate_invoice_image
from src.eval import EvaluationHarness, TrackScore
from src.trust import ConfidenceScorer
from src.patram.engine import PatramResult


class TestSyntheticData(unittest.TestCase):
    def test_invoice_generation(self):
        inv = generate_gst_invoice(0)
        assert "invoice_number" in inv
        assert "line_items" in inv
        assert inv["grand_total"] > 0
        for item in inv["line_items"]:
            assert item["qty"] > 0
            assert item["gst_rate"] in [0, 5, 12, 18]

    def test_invoice_image(self):
        import tempfile
        inv = generate_gst_invoice(99)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as f:
            generate_invoice_image(inv, f.name)
            from PIL import Image
            img = Image.open(f.name)
            assert img.size[0] > 0 and img.size[1] > 0


class TestEvaluation(unittest.TestCase):
    def test_track1_score(self):
        h = EvaluationHarness()
        score = h.evaluate_track1([{"f1": 0.8}], test_cases=15)
        assert score.total > 0
        assert score.results == 20.0

    def test_track2_score(self):
        h = EvaluationHarness()
        score = h.evaluate_track2({"has_baseline": True, "accuracy": 0.7})
        assert score.total > 0

    def test_track3_score(self):
        h = EvaluationHarness()
        score = h.evaluate_track3({"hallucination_rate": 0.1})
        assert score.total > 0

    def test_track4_score(self):
        h = EvaluationHarness()
        score = h.evaluate_track4({"target_documents": 30})
        assert score.total == 90.0  # eval(22) + results(25) + patram(16) + impact(14) + demo(13)
        assert score.results == 25.0  # full marks for 30+ docs


class TestTrust(unittest.TestCase):
    def test_confidence_verdict(self):
        result = PatramResult(
            markdown="Test output", json_fields={"a": 1, "b": 2},
            confidence=0.9, abstained=False, latency_ms=500, tokens_generated=10,
        )
        scorer = ConfidenceScorer()
        score = scorer.score(result)
        assert "composite_confidence" in score
        assert score["verdict"] in ["HIGH", "MEDIUM", "LOW", "REJECT"]

    def test_abstained_low_confidence(self):
        result = PatramResult(
            markdown="Cannot determine from image.",
            json_fields={}, confidence=0.2, abstained=True,
            latency_ms=200, tokens_generated=5,
        )
        scorer = ConfidenceScorer()
        score = scorer.score(result)
        assert score["verdict"] == "LOW"


if __name__ == "__main__":
    unittest.main(verbosity=2)
