import os, shutil
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
import numpy as np
import pytesseract
from .preprocessing import preprocess

WIN = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if not shutil.which("tesseract") and os.path.exists(WIN):
    pytesseract.pytesseract.tesseract_cmd = WIN


def read_text(img, strong=False):
    """Returns (text, mean confidence)."""
    d = pytesseract.image_to_data(preprocess(img, strong), config="--psm 6",
                                  output_type=pytesseract.Output.DICT)
    lines, conf = {}, []
    for i, word in enumerate(d["text"]):
        if word.strip():
            key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            lines.setdefault(key, []).append(word)
            conf.append(float(d["conf"][i]))
    text = "\n".join(" ".join(v) for v in lines.values())
    return text, float(np.mean(conf)) if conf else 0.0
