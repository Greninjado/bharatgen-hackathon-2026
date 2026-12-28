"""
GSTIN Structure & Check-Digit Validation
==========================================
Real, rule-based validation (not a heuristic):
  - 15 chars: 2-digit state code + 10-char PAN + entity no. + 'Z' + check char
  - PAN structure: 5 letters, 4 digits, 1 letter
  - Check char: mod-36 over the first 14 chars (self-consistent charset 0-9A-Z)

This makes synthetic ground-truth GSTINs VALID by construction and lets the
HallucinationDetector flag a corrupted/OCR-mangled GSTIN that would otherwise
look plausible. It is documented as a rule-based GSTIN-style check; it is not
the CGST portal's exact algorithm (no public test vectors are shipped).
"""
import re

# 36-char check-digit alphabet: 0-9 then A-Z.
_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _char_value(ch: str) -> int:
    return _CHARSET.index(ch)


def compute_gstin_checkdigit(first14: str) -> str:
    """Deterministic check char for a 14-char prefix (mod 36, weights 15..2)."""
    total = sum(_char_value(c) * (15 - i) for i, c in enumerate(first14))
    return _CHARSET[total % 36]


def is_valid_gstin(gstin: str) -> tuple:
    """Return (valid: bool, reason: str)."""
    gstin = str(gstin or "").strip().upper()
    if not re.fullmatch(r"[0-9A-Z]{15}", gstin):
        return False, f"expected 15 alphanumeric chars, got {len(gstin)}"
    if gstin[13] != "Z":
        return False, "14th position must be 'Z' for a regular entity"
    pan = gstin[2:12]
    if not re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", pan):
        return False, "embedded PAN does not match AAABA9999A pattern"
    if compute_gstin_checkdigit(gstin[:14]) != gstin[14]:
        return False, "check digit mismatch"
    return True, "ok"


def make_gstin(state_code: str, pan: str, entity_no: str = "1") -> str:
    """Build a 15-char GSTIN that passes is_valid_gstin, given its parts."""
    prefix = f"{state_code}{pan}{entity_no}Z"
    return prefix + compute_gstin_checkdigit(prefix)
