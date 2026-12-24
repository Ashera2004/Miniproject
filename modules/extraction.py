import re
from .ocr import read_text


def extract(img, strong=False):
    text, confidence = read_text(img, strong)
    out = {"items": [], "subtotal": None, "tax": None, "total": None,
           "confidence": confidence, "text": text}
    for line in out["text"].splitlines():
        m = re.search(r"^(.*?)[\s:₹$]*(\d[\d,]*\.\d{2})\s*$", line)
        if not m:
            continue
        label, val = m[1].strip(), float(m[2].replace(",", ""))
        low = label.lower().replace(" ", "")
        if "subtotal" in low: out["subtotal"] = val
        elif "total" in low: out["total"] = val
        elif re.match(r"(tax|gst|cgst|sgst|vat)", low):
            out["tax"] = round((out["tax"] or 0) + val, 2)
        else:
            q = re.match(r"(\d+)\s*[xX]\s*(.+)", label)
            out["items"].append((q[2], int(q[1]), val) if q else (label, 1, val))
    return out
