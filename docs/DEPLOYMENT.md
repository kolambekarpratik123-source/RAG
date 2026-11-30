# Deployment

Built and tested on Python 3.12, Windows 10.

```
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

Install Tesseract for scans and images. Without it those files are refused. The first `bge` start downloads two models
from Hugging Face; after that, set `HF_HUB_OFFLINE=1` to keep it offline.

- **Standalone:** `streamlit run frontend/app.py`
- **API mode:** `uvicorn backend.main:app --host 127.0.0.1 --port 8000`, then set `DEPLOYMENT_MODE=api` and run
  Streamlit. The API has no login, so keep it on 127.0.0.1.
- **Streamlit Community Cloud** (not tested): main file `frontend/app.py`, a `packages.txt` with `tesseract-ocr`, and
  the spaCy model wheel added to the requirements. Uploads then leave your computer before they are redacted, which
  defeats the privacy design, so use it only with the synthetic samples. Memory may be too small for the large spaCy
  model plus both retrieval models.

LLM keys go in `.env` (see `.env.example`).
