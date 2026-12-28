"""
Patram 1.5-7B Integration Module
=================================
Document AI: reads page images, parses structure, extracts fields,
outputs Markdown / HTML / JSON, and can abstain when uncertain.

Hardware: Apple M1 Max 64GB (MPS backend)
Model: bharatgenai/Patram1.5-7B (image-text-to-text, Apache 2.0)
"""
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
import io
import time
import logging
import re
import json as json_mod
from typing import Union
from dataclasses import dataclass

logger = logging.getLogger(__name__)

MODEL_ID = "bharatgenai/Patram1.5-7B"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "mps" else torch.float32

# The one extraction prompt used by both the demo and the evaluation script.
# It pins the output schema so model output can be scored against the
# flat ground-truth JSON (seller_name, buyer_gstin, line_items, ...).
EXTRACTION_PROMPT = """Extract all fields from this GST invoice as structured JSON with exactly these keys:
{
  "invoice_number": "...",
  "date": "DD/MM/YYYY",
  "seller_name": "...",
  "seller_gstin": "...",
  "seller_address": "...",
  "buyer_name": "...",
  "buyer_gstin": "...",
  "buyer_address": "...",
  "line_items": [{"item": "...", "qty": N, "unit_price": N, "gst_rate": N, "line_total": N}],
  "subtotal": N,
  "total_gst": N,
  "grand_total": N,
  "payment_terms": "..."
}
Use these exact flat keys — do not nest seller or buyer objects. If a field is
not visible in the image, write "Cannot determine" for that field."""


@dataclass
class PatramResult:
    """Structured output from Patram."""
    markdown: str
    json_fields: dict
    confidence: float
    abstained: bool
    latency_ms: float
    tokens_generated: int
    field_confidences: dict = None  # per-field confidence {field_name: float}


class PatramEngine:
    """Singleton wrapper around Patram 1.5-7B."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
            cls._instance._processor = None
            cls._instance._loaded = False
        return cls._instance

    def load(self) -> None:
        if self._loaded:
            return
        logger.info(f"Loading Patram 1.5-7B on {DEVICE}...")
        t0 = time.time()
        self._processor = AutoProcessor.from_pretrained(
            MODEL_ID, trust_remote_code=True,
        )
        self._model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, trust_remote_code=True,
            torch_dtype=DTYPE, device_map={"": DEVICE},
        )
        self._model.eval()
        self._loaded = True
        logger.info(f"Patram loaded in {time.time() - t0:.1f}s on {DEVICE}")

    def process(self, image, prompt: str, output_format: str = "json",
                max_tokens: int = 2048) -> PatramResult:
        """Process a document image with Patram."""
        self.load()

        if isinstance(image, str):
            img = Image.open(image).convert("RGB")
        elif isinstance(image, bytes):
            img = Image.open(io.BytesIO(image)).convert("RGB")
        else:
            img = image.convert("RGB")

        fmt_instr = {
            "json": "Respond ONLY with valid JSON. No explanation.",
            "markdown": "Respond with clean Markdown formatting.",
            "html": "Respond with clean HTML formatting.",
        }.get(output_format, "")

        full_prompt = f"{prompt}\n\n{fmt_instr}"
        # apply_chat_template returns a string with an <|image|> placeholder.
        # The processor expands that placeholder and tokenizes text + image together.
        chat_text = self._processor.apply_chat_template(
            [{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": full_prompt},
            ]}],
            add_generation_prompt=True,
        )
        inputs = self._processor(text=chat_text, images=[img], return_tensors="pt")
        inputs = {k: (v.to(DEVICE) if hasattr(v, "to") else v) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            t0 = time.time()
            outputs = self._model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=False,
                pad_token_id=self._processor.tokenizer.eos_token_id,
                output_scores=True, return_dict_in_generate=True,
            )
            latency_ms = (time.time() - t0) * 1000

        gen_ids = outputs.sequences[0][prompt_len:]
        generated = self._processor.decode(gen_ids, skip_special_tokens=True)
        markdown, json_fields, confidence, abstained = self._parse_output(
            generated, output_format
        )
        field_confidences = {}
        if output_format == "json" and json_fields:
            field_confidences = self._field_confidences(
                gen_ids, outputs.scores, json_fields
            )
            if field_confidences:
                confidence = round(
                    sum(field_confidences.values()) / len(field_confidences), 3
                )
        return PatramResult(
            markdown=markdown, json_fields=json_fields,
            confidence=confidence, abstained=abstained,
            latency_ms=latency_ms,
            tokens_generated=outputs.sequences.shape[1] - prompt_len,
            field_confidences=field_confidences or None,
        )

    def _field_confidences(self, gen_ids, scores, json_fields):
        """Per-field confidence from the model's own token probabilities.

        For each JSON key, average the probability the model assigned to the
        generated tokens that make up its value. This is the model's actual
        uncertainty — not a constant. Keys whose value spans cannot be located
        in the token stream are omitted.
        """
        if not scores:
            return {}
        # Rebuild the generated text token-by-token so we can map character
        # spans in the decoded text back to the tokens that produced them.
        tok_strs, spans = [], []
        pos = 0
        for tid in gen_ids.tolist():
            s = self._processor.decode([tid], skip_special_tokens=False)
            tok_strs.append(s)
            spans.append((pos, pos + len(s)))
            pos += len(s)
        text = "".join(tok_strs)
        # Probability of each generated token under the model's own distribution.
        probs = []
        for i, score in enumerate(scores):
            if i >= len(gen_ids):
                break
            p = torch.softmax(score[0].float(), dim=-1)
            probs.append(float(p[gen_ids[i]].item()))

        out = {}
        for key in json_fields:
            m = re.search(r'"' + re.escape(key) + r'"\s*:\s*', text)
            if not m:
                continue
            start = m.end()
            # The value runs to the next top-level comma or closing brace.
            depth = 0
            in_str = False
            esc = False
            end = start
            for ch in text[start:]:
                end += 1
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                elif ch == '"':
                    in_str = True
                elif ch in "[{":
                    depth += 1
                elif ch in "]}":
                    if depth == 0:
                        end -= 1
                        break
                    depth -= 1
                elif ch == "," and depth == 0:
                    end -= 1
                    break
            val_probs = [
                probs[i] for i, (s, e) in enumerate(spans)
                if e > start and s < end and i < len(probs)
            ]
            if val_probs:
                out[key] = round(sum(val_probs) / len(val_probs), 3)
        return out

    def _parse_output(self, text: str, fmt: str):
        abstained = any(kw in text.lower() for kw in [
            "cannot determine", "insufficient", "not visible",
            "unclear", "missing", "unable to", "don't know",
            "not provided",
        ])
        json_fields = {}
        if fmt == "json":
            match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
            if match:
                try:
                    json_fields = json_mod.loads(match.group(1))
                except json_mod.JSONDecodeError:
                    pass
            if not json_fields:
                match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
                if match:
                    try:
                        json_fields = json_mod.loads(match.group(0))
                    except json_mod.JSONDecodeError:
                        pass

        confidence = 0.5
        if json_fields and len(json_fields) >= 3:
            confidence = 0.8
        if not abstained and json_fields:
            confidence = 0.9
        if abstained:
            confidence = 0.2
        if "unclear" in text.lower() or "uncertain" in text.lower():
            confidence = min(confidence, 0.4)

        return text.strip(), json_fields, confidence, abstained

    def unload(self):
        if self._model is not None:
            del self._model, self._processor
            self._model = self._processor = None
            self._loaded = False
        if DEVICE == "mps":
            torch.mps.empty_cache()