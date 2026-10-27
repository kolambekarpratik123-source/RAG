"""PII Redactor web app.

Runs on your own computer: files are processed locally and never sent to
any outside service, so no API keys are needed.

    python app.py            # then open http://127.0.0.1:5000

Uploaded and redacted files live in a temporary folder and are deleted
after JOB_TTL_MINUTES, or straight away when you press "Delete now".
"""

import io
import os
import shutil
import tempfile
import threading
import time
import uuid
import webbrowser
import zipfile

from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

import PII_2 as pii
from PII_2 import pymupdf

MAX_UPLOAD_MB = int(os.environ.get("PII_MAX_UPLOAD_MB", "50"))
JOB_TTL_MINUTES = int(os.environ.get("PII_JOB_TTL_MINUTES", "30"))
HOST = os.environ.get("PII_HOST", "127.0.0.1")  # local only by default
PORT = int(os.environ.get("PII_PORT", "5000"))

KINDS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "text", ".csv": "text", ".md": "text", ".log": "text",
    ".png": "image", ".jpg": "image", ".jpeg": "image",
    ".bmp": "image", ".tif": "image", ".tiff": "image",
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = tempfile.mkdtemp(prefix="pii_redactor_")

app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

jobs = {}                       # job id -> info dict
jobs_lock = threading.Lock()
redact_lock = threading.Lock()  # one redaction at a time (the NLP model is shared)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _looks_valid(path, kind):
    """Check the file content matches its extension."""
    with open(path, "rb") as f:
        head = f.read(8)
    if kind == "pdf":
        return head.startswith(b"%PDF")
    if kind == "docx":
        return head.startswith(b"PK") and zipfile.is_zipfile(path)
    return True  # text and images are checked when they are read


def _get_job(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        abort(404, description="This file has expired or was deleted. Upload it again.")
    return job


def _delete_job(job_id):
    with jobs_lock:
        job = jobs.pop(job_id, None)
    if job:
        shutil.rmtree(job["dir"], ignore_errors=True)


def _cleanup_loop():
    while True:
        time.sleep(60)
        cutoff = time.time() - JOB_TTL_MINUTES * 60
        with jobs_lock:
            old = [j for j, info in jobs.items() if info["created"] < cutoff]
        for j in old:
            _delete_job(j)


def _docx_text(path):
    """Plain-text view of a .docx for the preview (body and tables, in order)."""
    from docx import Document
    from docx.oxml.ns import qn
    doc = Document(path)
    lines = []
    for block in doc.element.body.iterchildren():
        if block.tag == qn("w:p"):
            lines.append("".join(t.text or "" for t in block.iter(qn("w:t"))))
        elif block.tag == qn("w:tbl"):
            for row in block.iter(qn("w:tr")):
                cells = ["".join(t.text or "" for t in c.iter(qn("w:t"))) for c in row.iter(qn("w:tc"))]
                lines.append(" | ".join(cells))
    return "\n".join(lines)


@app.after_request
def _security_headers(resp):
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' blob: data:; style-src 'self'; "
        "script-src 'self'; frame-ancestors 'none'")
    return resp


@app.errorhandler(404)
@app.errorhandler(400)
@app.errorhandler(413)
def _json_error(e):
    msg = getattr(e, "description", str(e))
    if getattr(e, "code", None) == 413:
        msg = f"File is too big. The limit is {MAX_UPLOAD_MB} MB."
    return jsonify(error=msg), getattr(e, "code", 500)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/status")
def status():
    return jsonify(ocr_available=bool(pii.TESSERACT_CMD), max_upload_mb=MAX_UPLOAD_MB,
                   ttl_minutes=JOB_TTL_MINUTES)


@app.post("/api/redact")
def redact():
    upload = request.files.get("file")
    if not upload or not upload.filename:
        abort(400, description="No file was uploaded.")
    name = secure_filename(upload.filename) or "upload"
    ext = os.path.splitext(name)[1].lower()
    kind = KINDS.get(ext)
    if not kind:
        abort(400, description=f"Unsupported file type '{ext}'. Use PDF, Word (.docx), text or an image.")

    job_id = uuid.uuid4().hex
    job_dir = os.path.join(WORK_DIR, job_id)
    os.makedirs(job_dir)
    src = os.path.join(job_dir, "original" + ext)
    dst = os.path.join(job_dir, "redacted" + ext)
    upload.save(src)

    if not _looks_valid(src, kind):
        shutil.rmtree(job_dir, ignore_errors=True)
        abort(400, description=f"This doesn't look like a real {ext} file.")

    try:
        with redact_lock:
            report = pii.redact_file(src, dst)
    except Exception as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        return jsonify(error=f"Redaction failed, nothing was saved: {e}"), 422

    pages = 1
    if kind == "pdf":
        with pymupdf.open(dst) as d:
            pages = d.page_count

    base = os.path.splitext(name)[0]
    with jobs_lock:
        jobs[job_id] = {"dir": job_dir, "src": src, "dst": dst, "kind": kind,
                        "download_name": f"{base}_redacted{ext}", "created": time.time()}
    return jsonify(job=job_id, kind=kind, pages=pages, name=name,
                   download_name=f"{base}_redacted{ext}",
                   redactions=report["redactions"], warnings=report["warnings"])


@app.get("/api/preview/<job_id>/<side>/<int:page>")
def preview(job_id, side, page):
    """PNG of one page (PDF) or the image itself, before or after."""
    job = _get_job(job_id)
    if side not in ("original", "redacted"):
        abort(404)
    path = job["src"] if side == "original" else job["dst"]
    if job["kind"] == "pdf":
        with pymupdf.open(path) as d:
            if not 0 <= page < d.page_count:
                abort(404)
            png = d[page].get_pixmap(dpi=110).tobytes("png")
        return send_file(io.BytesIO(png), mimetype="image/png")
    if job["kind"] == "image":
        img = pii._imread(path)
        ok, buf = pii.cv2.imencode(".png", img)
        return send_file(io.BytesIO(buf.tobytes()), mimetype="image/png")
    abort(404)


@app.get("/api/text/<job_id>/<side>")
def text_preview(job_id, side):
    job = _get_job(job_id)
    if side not in ("original", "redacted") or job["kind"] not in ("docx", "text"):
        abort(404)
    path = job["src"] if side == "original" else job["dst"]
    text = _docx_text(path) if job["kind"] == "docx" else pii._read_text(path)[0]
    return jsonify(text=text[:200_000])


@app.get("/api/download/<job_id>")
def download(job_id):
    job = _get_job(job_id)
    return send_file(job["dst"], as_attachment=True, download_name=job["download_name"])


@app.post("/api/delete/<job_id>")
def delete(job_id):
    _delete_job(job_id)
    return jsonify(ok=True)


def main():
    threading.Thread(target=_cleanup_loop, daemon=True).start()
    print("Loading the PII model (first start can take a minute)...")
    pii.get_analyzer()
    url = f"http://{'127.0.0.1' if HOST in ('0.0.0.0', '127.0.0.1') else HOST}:{PORT}"
    print(f"PII Redactor running at {url}  (Ctrl+C to stop)")
    if not os.environ.get("PII_NO_BROWSER"):
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        app.run(host=HOST, port=PORT, debug=False, threaded=True)
    finally:
        shutil.rmtree(WORK_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
