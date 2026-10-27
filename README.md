# PII Redactor

Removes personal data (names, emails, phone numbers, Aadhaar/PAN, card numbers, addresses, dates of birth...) from PDF, Word, text and image files. Everything runs on your computer with free, open-source tools: no API keys, no uploads to anyone.

## Setup (once)

```
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

Install Tesseract OCR for scanned PDFs and images (Windows installer: https://github.com/UB-Mannheim/tesseract/wiki). If it isn't in the default location, set `TESSERACT_CMD` to its path.

## Use it

- **Website:** double-click `run_website.bat` (or `python app.py`). Your browser opens http://127.0.0.1:5000. Drop a file, check the side-by-side preview, download.
- **Desktop app:** `python pii_gui.py`
- **Command line:** `python PII_2.py input.pdf -o output.pdf`

## How PDFs keep their format

Only the words that contain personal data are blacked out, and their characters are deleted from the file. Everything else stays exactly where it was: fonts, tables, colours, images, page size, page count, bookmarks, links and form fields. Form fields keep working; only personal values inside them are replaced. Scanned pages are read with OCR and covered the same way.

## Settings (environment variables)

| Variable | Default | What it does |
|---|---|---|
| `PII_SCORE_THRESHOLD` | 0.3 | Lower catches more, but with more false alarms |
| `PII_IGNORE_ENTITIES` | ORGANIZATION,URL | Types that are not redacted |
| `PII_JOB_TTL_MINUTES` | 30 | How long the website keeps files |
| `PII_MAX_UPLOAD_MB` | 50 | Upload size limit |
| `PII_HOST` | 127.0.0.1 | Keep this. Changing it exposes the site to your network |

## Tests

`python -m pytest tests -v`

Automatic detection can still miss things. Always look at the redacted file before sharing it.

![Website: original vs redacted PDF](docs/website_pdf_before_after.png)
