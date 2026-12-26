#!/usr/bin/env python3
"""Generate 30+ synthetic GST invoices for Track 4 corpus requirement."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.synthetic import generate_test_corpus
generate_test_corpus(n=35, output_dir="data/synthetic")
print("Generated 35 synthetic GST invoices in data/synthetic/")
