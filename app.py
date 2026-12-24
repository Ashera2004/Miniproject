from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from modules import extraction, history, ocr, recovery, reinforcement, robustness, samples, validation

st.set_page_config(page_title="Image-to-Structured Data Robustness", layout="wide")
st.title("Image-to-Structured Data Robustness System")

def show(x):
    st.table(pd.DataFrame(x["items"], columns=["Item", "Qty", "Amount"]))
    st.json({k: x[k] for k in ("subtotal", "tax", "total")})
    st.metric("OCR confidence", f"{x['confidence']:.1f}%")

source = st.sidebar.radio("Document source", ["Sample document", "Upload image"])
if source == "Sample document":
    seed = st.sidebar.number_input("Sample number", 0, 999, 0)
    img = samples.make_document(int(seed))[0]
else:
    up = st.sidebar.file_uploader("JPG or PNG", ["jpg", "jpeg", "png"])
    if not up:
        st.info("Upload a document image to begin.")
        st.stop()
    try:
        img = Image.open(up)
        img.load()
    except Exception:
        st.error("This file could not be read. Try another image.")
        st.stop()

try:
    data = extraction.extract(img)
except ocr.pytesseract.TesseractNotFoundError:
    st.error("Tesseract is not installed or not on PATH. See README.txt.")
    st.stop()

t1, t2, t4, t3 = st.tabs(["Extraction and validation", "Adversarial test", "RL recovery", "RL decision"])
with t1:
    a, b = st.columns(2)
    a.image(img, caption="Input")
    with b:
        show(data)
    st.table(pd.DataFrame(validation.validate(data), columns=["Rule", "Result"]))
    st.download_button("Download JSON", pd.Series(data).to_json(), "extracted_data.json")
    if st.button("Save to history"):
        history.save(f"Sample {seed}" if source == "Sample document" else up.name, data)
        st.success("Saved.")
    with st.expander("Saved records"):
        st.table(pd.DataFrame(history.recent(), columns=["Time", "Document"]))
    with st.expander("Raw OCR text"):
        st.text(data["text"])
with t2:
    q = st.slider("Query budget", 10, 100, 40)
    eps = st.slider("Perturbation strength (grey levels)", 20, 120, 60)
    if st.button("Run attack"):
        with st.spinner("Querying the OCR pipeline..."):
            adv, clean, out, used = robustness.attack(img, q, eps)
        st.session_state["adv"] = (img.tobytes(), adv, clean)
        a, b = st.columns(2)
        a.image(img, caption="Original")
        b.image(adv, caption=f"Perturbed ({used} queries)")
        changed = robustness.wrong_fields(out, clean)
        if changed:
            st.error("Attack changed: " + ", ".join(changed))
        else:
            st.success("No field changed within this budget. This does not certify robustness.")
        with a:
            show(clean)
        with b:
            show(out)
        st.table(pd.DataFrame(validation.validate(out), columns=["Rule on perturbed output", "Result"]))
with t4:
    saved = st.session_state.get("adv")
    if not saved or saved[0] != img.tobytes():
        st.info("Run the adversarial test first.")
    else:
        _, adv, clean = saved
        before = extraction.extract(adv)
        action, after, passed, tries = recovery.recover(adv)
        a, b = st.columns(2)
        a.image(adv, caption="Perturbed input")
        b.image(recovery.apply(adv, action), caption=f"Cleaned: {action}")
        with a:
            show(before)
        with b:
            show(after)
        st.write(f"Values matching the original extraction: {recovery.accuracy(before, clean):.0%} "
                 f"before, {recovery.accuracy(after, clean):.0%} after ({tries} attempts).")
        if passed:
            st.success("All validation rules pass.")
        else:
            st.warning("Rules still fail or were skipped. Send for manual review.")

with t3:
    if st.button("Get decision"):
        st.subheader(reinforcement.decide(np.load(Path(__file__).parent / "modules" / "policy.npy"), data))
        st.caption("Trained on 60 synthetic, degraded documents. Reward: correct accept +1, "
                   "wrong accept -1, reprocessing costs 0.2, manual review 0.3.")
