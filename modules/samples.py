import numpy as np
from PIL import Image, ImageDraw, ImageFont


def make_document(seed=0):
    """Synthetic business document with known correct values."""
    r = np.random.default_rng(seed)
    names = ["Printer", "Monitor", "Keyboard", "Router", "Scanner", "Webcam", "Cable"]
    items = [(str(n), int(r.integers(1, 4)), int(r.integers(40, 250)))
             for n in r.choice(names, 3, replace=False)]
    items = [(n, q, q * p) for n, q, p in items]
    sub = sum(a for *_, a in items)
    tax = round(sub * 0.05, 2)
    truth = {"items": items, "subtotal": float(sub), "tax": tax, "total": round(sub + tax, 2)}
    img = Image.new("L", (600, 520), 255)
    d = ImageDraw.Draw(img)
    f = ImageFont.load_default(size=30)
    d.text((180, 30), "TAX INVOICE", font=f, fill=0)
    rows = [(f"{q} x {n}", a) for n, q, a in items]
    rows += [("Subtotal", sub), ("Tax", tax), ("Total", truth["total"])]
    for i, (label, val) in enumerate(rows):
        y = 110 + i * 55 + (30 if i >= 3 else 0)
        d.text((50, y), label, font=f, fill=0)
        d.text((420, y), f"{val:.2f}", font=f, fill=0)
    return img, truth
