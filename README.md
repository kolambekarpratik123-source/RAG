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
| `PII_REFINE` | 1 | Corrections for capitalised names, Indian addresses, UPI IDs and durations (0 turns them off) |
| `PII_VISUAL` | 1 | Black out pictures, barcodes, QR codes and labelled values such as "Seat No." or "Mother" (0 turns it off) |
| `PII_JOB_TTL_MINUTES` | 30 | How long the website keeps files |
| `PII_MAX_UPLOAD_MB` | 50 | Upload size limit |
| `PII_HOST` | 127.0.0.1 | Keep this. Changing it exposes the site to your network |

## Tests

`python -m pytest tests -v`

Automatic detection can still miss things. Always look at the redacted file before sharing it.

![Website: original vs redacted PDF](docs/website_pdf_before_after.png)

# Private document research assistant (RAG)

Ask cited questions about your documents. Each file goes through `PII_2.py` on this computer before it is chunked, embedded or shown to a language model. The redactor above is used the same way as before.

```
streamlit run frontend/app.py
python scripts/generate_sample_data.py
python scripts/run_benchmark_cli.py
python -m pytest tests -q
```

The default LLM is an offline mock, so no API key is needed. Gemini, OpenAI-compatible servers and Ollama are set in `.env` (see `.env.example`). More: [architecture](docs/ARCHITECTURE.md), [evaluation](docs/EVALUATION_METHODOLOGY.md), [deployment](docs/DEPLOYMENT.md).

## Privacy: best effort, not zero leakage

Tests check that planted PII in the sample PDFs never reaches the index, the database or a prompt. They cannot show that everything in a real document is found. Check the redacted preview.

`core/detection_refiner.py` corrects some of Presidio's detections for every entry point: website, desktop app, command line and RAG. Switch it off with `PII_REFINE=0` (redactor) or `REFINE_DETECTION=false` (RAG). Results on 40 short examples written after the rules and not used to change them:

| | Without corrections | With corrections |
|---|---|---|
| Names in capitals removed | 4/8 | 7/8 |
| Indian addresses removed (every checked part) | 0/7 | 6/7 |
| UPI IDs removed | 1/4 | 4/4 |
| Durations kept | 2/8 | 7/8 |
| Dates and ages removed | 5/5 | 5/5 |
| Harmless lookalikes kept | 8/8 | 6/8 |

The corrections over-redact a little more: "Post the update to the channel 100200" and "The doctor: GDPR COMPLIANCE" are now redacted. Still missed: `cc DEEPA THAKUR` (first name) and `B-12, Vasant Vihar, New Delhi 110057` (house number).

**Pictures, codes and form fields.** Embedded pictures are blacked out, including logos. In scans and image files a photo is found as a solid patch on a light page, without face recognition, so these can be missed: a face that fills the image, a photo on a dark or busy background, and a picture with text printed over it. Barcodes, QR codes and profile links (LinkedIn, GitHub and similar) are removed, as are values after labels such as "Seat No.", "PRN", "Name" and "Mother". Labels the rules do not know are missed, and handwritten signatures drawn as lines are not detected.

## Benchmark

Embedding backend: bge. Generator: offline mock.

| Corpus | Mode | P@5 | R@5 | MRR | nDCG@5 | R@5 (non-PII answers) | Faithfulness | Citation validity | Refusals (non-PII) | Refusals (PII answers) | PII answered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unredacted | dense | 0.200 | 1.000 | 0.950 | 0.962 | 1.000 | 1.000 | 1.000 | 0.083 | 0.000 | 0.333 |
| unredacted | hybrid | 0.200 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.083 | 0.000 | 0.333 |
| unredacted | hybrid_rerank | 0.200 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.083 | 0.000 | 0.333 |
| redacted | dense | 0.160 | 0.800 | 0.800 | 0.800 | 1.000 | 1.000 | 1.000 | 0.083 | 0.000 | 0.000 |
| redacted | hybrid | 0.160 | 0.800 | 0.747 | 0.759 | 1.000 | 1.000 | 1.000 | 0.083 | 0.000 | 0.000 |
| redacted | hybrid_rerank | 0.160 | 0.800 | 0.800 | 0.800 | 1.000 | 1.000 | 1.000 | 0.083 | 0.000 | 0.000 |

Planted PII strings found in the index: unredacted 25/25, redacted 0/25. Entities detected and protected: 29.

| Mode | Δ Recall | Δ nDCG | Δ Faithfulness | Δ Recall (non-PII answers) |
|---|---|---|---|---|
| dense | -0.200 | -0.162 | +0.000 | +0.000 |
| hybrid | -0.200 | -0.241 | +0.000 | +0.000 |
| hybrid_rerank | -0.200 | -0.200 | +0.000 | +0.000 |

Before the corrections, Recall@5 on the redacted corpus was 0.400 overall and 0.500 on questions whose answers are not PII. The corrections were written after seeing which benchmark questions failed, so the improvement here is optimistic. The three remaining misses are questions whose answer is PII. The set is small, so it cannot separate the retrieval modes.

The full results are in [data/benchmark_results](data/benchmark_results) as Markdown, CSV and JSON.

## Screenshots

All documents shown are the synthetic samples in `data/sample_pdfs`.

**Sanitize and upload**
![Original and redacted page side by side](docs/rag_sanitize.png)

**Private research chat**
![A cited answer with personal details removed from the question](docs/rag_chat.png)

**Benchmark**
![Recall on the unredacted and redacted samples](docs/rag_benchmark.png)

**Analytics**
![Entities blocked by category](docs/rag_analytics.png)
