"""
Synthetic Test Document Generator
====================================
Generates Indian GST invoices, land records, and other documents
for testing Patram's extraction capabilities.
"""
import json
import random
import string
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

random.seed(42)

# Indian names, cities, GSTIN patterns
COMPANIES = [
    "Sharma Enterprises Pvt Ltd", "Patel & Sons Trading Co",
    "Kumar Industries", "Singh Logistics Pvt Ltd",
    "Reddy Technologies", "Joshi Fabrics & Textiles",
    "Agarwal Electronics", "Mukherjee Pharma",
    "Nair Coconut Traders", "Desai Dairy Products",
    "Iyer IT Solutions", "Chopra Automobiles",
    "Bhatt Construction Co", "Mehta Jewellery",
    "Gupta Food Products", "Reddy & Reddy Advocates",
]

CITIES = [
    "Mumbai, Maharashtra", "Delhi", "Bangalore, Karnataka",
    "Chennai, Tamil Nadu", "Hyderabad, Telangana",
    "Kolkata, West Bengal", "Pune, Maharashtra",
    "Ahmedabad, Gujarat", "Jaipur, Rajasthan",
    "Lucknow, Uttar Pradesh", "Chandigarh", "Indore, Madhya Pradesh",
]

PRODUCTS = [
    ("Laptop", 45000, 18), ("Office Chair", 5500, 18),
    ("Printer Paper (ream)", 450, 12), ("USB-C Cable", 350, 18),
    ("Wireless Mouse", 899, 18), ("LED Monitor 24\"", 12500, 18),
    ("Desk Lamp", 1200, 12), ("Hard Drive 1TB", 4200, 18),
    ("Webcam HD", 2800, 18), ("Keyboard Mechanical", 3500, 18),
    ("UPS 1KVA", 6500, 18), ("Network Switch 8-port", 3200, 18),
    ("Software License", 15000, 18), ("Consulting Hours", 5000, 5),
    ("Server Rack", 25000, 18), ("Fiber Cable (m)", 150, 12),
]


def generate_gstin() -> str:
    """Generate a structurally VALID GSTIN (state code + PAN + 'Z' + check digit).

    Uses the real CGST check-digit rule so ground-truth values pass
    src/trust/gstin.py validation. The old version emitted 15 random chars,
    which would never validate — a tell that the data was fake.
    """
    from src.trust.gstin import make_gstin
    state_codes = ["27", "29", "36", "33", "07", "06", "19", "24", "08", "09"]
    pan = ("".join(random.choices(string.ascii_uppercase, k=5)) +
           "".join(random.choices(string.digits, k=4)) +
           random.choice(string.ascii_uppercase))
    return make_gstin(random.choice(state_codes), pan)


def generate_invoice_number() -> str:
    return f"INV-{random.randint(1000, 9999)}/{random.randint(2023, 2025)}"


def generate_gst_invoice(index: int) -> dict:
    """Generate one synthetic GST invoice as structured data."""
    seller = random.choice(COMPANIES)
    buyer = random.choice([c for c in COMPANIES if c != seller])
    date = datetime(2024, 1, 1) + timedelta(days=random.randint(0, 365))

    # 1-5 line items
    items = random.sample(PRODUCTS, k=random.randint(1, 5))
    line_items = []
    subtotal = 0
    total_gst = 0

    for name, base_price, gst_rate in items:
        qty = random.randint(1, 10)
        price = base_price * random.choice([1, 1.1, 0.95])  # slight variation
        line_total = round(qty * price, 2)
        gst_amt = round(line_total * gst_rate / 100, 2)
        subtotal += line_total
        total_gst += gst_amt
        line_items.append({
            "item": name, "qty": qty, "unit_price": round(price, 2),
            "gst_rate": gst_rate, "gst_amount": gst_amt,
            "line_total": line_total,
        })

    grand_total = round(subtotal + total_gst, 2)

    return {
        "invoice_number": generate_invoice_number(),
        "date": date.strftime("%d/%m/%Y"),
        "seller_name": seller,
        "seller_gstin": generate_gstin(),
        "seller_address": f"{random.randint(1,999)} {random.choice(['MG Road','Park Street','Nehru Place','Commercial St','Market Road'])}, {random.choice(CITIES)}",
        "buyer_name": buyer,
        "buyer_gstin": generate_gstin(),
        "buyer_address": f"{random.randint(1,999)} {random.choice(['Gandhi Nagar','Industrial Area','Tech Park','Business Center'])}",
        "line_items": line_items,
        "subtotal": round(subtotal, 2),
        "total_gst": round(total_gst, 2),
        "grand_total": grand_total,
        "payment_terms": random.choice(["Net 30", "Net 15", "Immediate", "Net 60"]),
    }


def generate_invoice_image(invoice: dict, output_path: str) -> str:
    """Render a synthetic invoice as an image (no template needed)."""
    width, height = 600, 800 + len(invoice["line_items"]) * 60
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    try:
        font_title = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
        font_header = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
        font_body = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
        font_bold = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
    except (OSError, IOError):
        font_title = font_header = font_body = font_bold = ImageFont.load_default()

    y = 20
    # Header
    draw.text((20, y), "TAX INVOICE", fill="black", font=font_title)
    y += 40

    def draw_line(text, indent=0, bold=False, font=None):
        nonlocal y
        f = font_bold if bold else font_body
        draw.text((20 + indent, y), text, fill="black", font=f)
        y += 22

    def draw_separator():
        nonlocal y
        draw.line([(20, y), (580, y)], fill="gray", width=1)
        y += 8

    # Invoice meta
    draw_line(f"Invoice: {invoice['invoice_number']}")
    draw_line(f"Date: {invoice['date']}")
    draw_separator()

    # Seller
    draw_line("SELLER", bold=True)
    draw_line(invoice["seller_name"])
    draw_line(f"GSTIN: {invoice['seller_gstin']}")
    draw_line(invoice["seller_address"])
    draw_separator()

    # Buyer
    draw_line("BUYER", bold=True)
    draw_line(invoice["buyer_name"])
    draw_line(f"GSTIN: {invoice['buyer_gstin']}")
    draw_line(invoice["buyer_address"])
    draw_separator()

    # Items header
    draw_line("ITEM                    QTY    PRICE    GST%    TOTAL", bold=True)
    draw_separator()

    for item in invoice["line_items"]:
        name = item["item"][:25].ljust(25)
        draw_line(f"{name} {item['qty']:3d}  {item['unit_price']:8.0f}  {item['gst_rate']:5d}%  {item['line_total']:8.0f}")

    draw_separator()
    draw_line(f"Subtotal:    Rs. {invoice['subtotal']:>10,.2f}", bold=True)
    draw_line(f"Total GST:   Rs. {invoice['total_gst']:>10,.2f}", bold=True)
    draw_line(f"Grand Total: Rs. {invoice['grand_total']:>10,.2f}", bold=True)
    draw_separator()
    draw_line(f"Payment Terms: {invoice['payment_terms']}")

    img.save(output_path)
    return output_path


def generate_test_corpus(n: int = 30, output_dir: str = "data/synthetic") -> list:
    """Generate n synthetic GST invoices as images + JSON ground truth."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    dataset = []
    for i in range(n):
        invoice = generate_gst_invoice(i)
        img_path = str(out / f"invoice_{i:03d}.png")
        json_path = str(out / f"invoice_{i:03d}.json")

        generate_invoice_image(invoice, img_path)
        Path(json_path).write_text(json.dumps(invoice, indent=2))

        dataset.append({
            "id": f"invoice_{i:03d}",
            "image_path": img_path,
            "ground_truth": json_path,
            "ground_truth_data": invoice,
        })

    logger.info(f"Generated {n} synthetic GST invoices in {output_dir}")
    return dataset
