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
        inputs = self._processor.apply_chat_template(
            [{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": full_prompt},
            ]}],
            add_generation_prompt=True, return_tensors="pt"
        ).to(DEVICE)

        with torch.no_grad():
            t0 = time.time()
            outputs = self._model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=False,
                pad_token_id=self._processor.tokenizer.eos_token_id,
            )
            latency_ms = (time.time() - t0) * 1000

        generated = self._processor.decode(
            outputs[0][inputs.shape[1]:], skip_special_tokens=True
        )
        markdown, json_fields, confidence, abstained = self._parse_output(
            generated, output_format
        )
        return PatramResult(
            markdown=markdown, json_fields=json_fields,
            confidence=confidence, abstained=abstained,
            latency_ms=latency_ms,
            tokens_generated=outputs.shape[1] - inputs.shape[1],
        )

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