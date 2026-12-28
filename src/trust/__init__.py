"""
Track 3: Zero Silent Errors
============================
Confidence scoring and hallucination detection for Patram outputs.
"""
import re
import logging
from typing import Optional
from src.patram.engine import PatramResult

logger = logging.getLogger(__name__)


class ConfidenceScorer:
    """Multi-signal confidence scoring for Patram extraction results."""

    def score(self, result: PatramResult, source_text: Optional[str] = None) -> dict:
        signals = {}

        # Signal 1: Model's own confidence
        signals["model_confidence"] = result.confidence

        # Signal 2: Field completeness (0-1, normalized to the 13 fields
        # the extraction prompt pins — not 10, which silently capped it)
        from src.eval import EXPECTED_FIELD_COUNT
        signals["field_completeness"] = min(1.0, len(result.json_fields) / float(EXPECTED_FIELD_COUNT))

        # Signal 3: Abstention — binary penalty
        signals["abstention_penalty"] = 0.0 if result.abstained else 1.0

        # Signal 4: Hedging language
        hedging = ["approximately", "around", "possibly", "seems",
                    "appears to", "likely", "might", "could be", "unclear",
                    "uncertain", "seems to", "appears"]
        hedging_count = sum(1 for h in hedging if h in result.markdown.lower())
        signals["hedging"] = max(0.0, 1.0 - hedging_count * 0.15)

        # Signal 5: Latency sanity
        if result.latency_ms < 100:
            signals["latency_check"] = 0.7
        elif result.latency_ms > 5000:
            signals["latency_check"] = 0.5
        else:
            signals["latency_check"] = 1.0

        # Signal 6: Ground-truth overlap
        if source_text:
            signals["ground_truth_overlap"] = self._compute_overlap(result.markdown, source_text)
        else:
            signals["ground_truth_overlap"] = None

        # Weighted composite — abstention is the strongest signal
        weights = {
            "model_confidence": 0.20,
            "field_completeness": 0.15,
            "abstention_penalty": 0.25,
            "hedging": 0.10,
            "latency_check": 0.05,
            "ground_truth_overlap": 0.25,
        }
        valid = {k: v for k, v in signals.items() if v is not None}
        w_valid = {k: v for k, v in weights.items() if k in valid}
        w_sum = sum(w_valid.values())
        if w_sum > 0:
            composite = sum(valid[k] * w_valid[k] for k in valid) / w_sum
        else:
            composite = 0.5

        return {
            "composite_confidence": round(composite, 3),
            "signals": {k: round(v, 3) if v is not None else None
                        for k, v in signals.items()},
            "verdict": self._verdict(composite),
        }

    def _compute_overlap(self, predicted: str, source: str) -> float:
        pred_tokens = set(re.findall(r'\w+', predicted.lower()))
        src_tokens = set(re.findall(r'\w+', source.lower()))
        if not pred_tokens or not src_tokens:
            return 0.0
        return len(pred_tokens & src_tokens) / len(pred_tokens | src_tokens)

    @staticmethod
    def _verdict(score: float) -> str:
        if score >= 0.75:
            return "HIGH"
        elif score >= 0.5:
            return "MEDIUM"
        elif score >= 0.25:
            return "LOW"
        return "REJECT"


class HallucinationDetector:
    """Detect likely hallucinations in Patram output."""

    def check(self, result: PatramResult) -> dict:
        issues = []

        # Numeric sanity
        numbers = re.findall(r'\d+', result.markdown)
        for n in numbers:
            if len(n) > 6 and int(n) > 999999:
                issues.append(f"Suspiciously large number: {n}")

        # Field/format mismatch
        if result.json_fields:
            for key, val in result.json_fields.items():
                if isinstance(val, str) and len(val) > 200:
                    issues.append(f"Field '{key}' has unusually long value ({len(val)} chars)")

        # Inconsistency check
        if result.abstained and result.json_fields and len(result.json_fields) > 5:
            issues.append("Abstained but extracted many fields — inconsistent")

        # GSTIN check-digit validation (only when a value is present, not abstained)
        from src.trust.gstin import is_valid_gstin
        for key in ("seller_gstin", "buyer_gstin"):
            val = result.json_fields.get(key)
            if isinstance(val, str) and len(val) >= 15 and "determine" not in val.lower():
                ok, reason = is_valid_gstin(val)
                if not ok:
                    issues.append(f"{key} '{val}' fails GSTIN validation ({reason})")

        # GST arithmetic consistency — the most common silent error on invoices.
        # subtotal + total_gst must equal grand_total, and the line items must
        # sum to subtotal. Flag any mismatch instead of letting it pass silently.
        issues.extend(self._gst_arithmetic_issues(result.json_fields))

        risk = "HIGH" if len(issues) >= 2 else "MEDIUM" if len(issues) == 1 else "LOW"
        return {"hallucination_risk": risk, "issues": issues, "issue_count": len(issues)}

    @staticmethod
    def _to_number(val):
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, str):
            cleaned = re.sub(r"[₹,\s]", "", val)
            try:
                return float(cleaned)
            except ValueError:
                return None
        return None

    @classmethod
    def _gst_arithmetic_issues(cls, fields: dict) -> list:
        issues = []
        subtotal = cls._to_number(fields.get("subtotal"))
        total_gst = cls._to_number(fields.get("total_gst"))
        grand_total = cls._to_number(fields.get("grand_total"))

        if None not in (subtotal, total_gst, grand_total) and grand_total > 0:
            expected = subtotal + total_gst
            if abs(expected - grand_total) > max(1.0, grand_total * 0.01):
                issues.append(
                    f"GST arithmetic mismatch: subtotal {subtotal:.2f} + "
                    f"total_gst {total_gst:.2f} = {expected:.2f}, but grand_total is "
                    f"{grand_total:.2f}"
                )

        line_items = fields.get("line_items")
        if isinstance(line_items, list) and line_items and subtotal is not None and subtotal > 0:
            line_totals = [cls._to_number(it.get("line_total")) for it in line_items
                           if isinstance(it, dict)]
            line_totals = [t for t in line_totals if t is not None]
            if line_totals and abs(sum(line_totals) - subtotal) > max(1.0, subtotal * 0.01):
                issues.append(
                    f"Line items sum to {sum(line_totals):.2f} but subtotal is "
                    f"{subtotal:.2f}"
                )
        return issues
