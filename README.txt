1. Install Tesseract OCR (Windows: UB-Mannheim installer, default folder;
   Mac: brew install tesseract; Linux: sudo apt install tesseract-ocr).
2. pip install -r requirements.txt
3. streamlit run app.py
outputs/ is reserved for exported reports.
To retrain the recovery policy: python -m modules.train_recovery
