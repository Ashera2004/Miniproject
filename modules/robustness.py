import numpy as np
from PIL import Image, ImageOps
from .extraction import extract


def wrong_fields(x, ref):
    bad = [k for k in ("subtotal", "tax", "total") if x[k] != ref[k]]
    if [a for *_, a in x["items"]] != [a for *_, a in ref["items"]]:
        bad.append("item amounts")
    return bad


def attack(img, queries=30, eps=60, seed=1):
    """Query-based random search: keeps patch changes that hurt OCR. Uses outputs only."""
    r = np.random.default_rng(seed)
    base = np.array(ImageOps.exif_transpose(img).convert("L"), dtype=np.int16)
    clean = extract(img)
    best, best_x, best_score = base.copy(), clean, -1.0
    for n in range(1, queries + 1):
        cand = best.copy()
        for _ in range(40):
            y, x = r.integers(0, base.shape[0] - 8), r.integers(0, base.shape[1] - 8)
            cand[y:y+8, x:x+8] = base[y:y+8, x:x+8] + r.choice([-eps, eps])
        cand = np.clip(cand, 0, 255)
        out = extract(Image.fromarray(cand.astype(np.uint8)))
        score = 100 * len(wrong_fields(out, clean)) + 100 - out["confidence"]
        if score > best_score:
            best, best_x, best_score = cand, out, score
        if wrong_fields(best_x, clean):
            break
    return Image.fromarray(best.astype(np.uint8)), clean, best_x, n
