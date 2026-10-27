"""Web app tests: upload, preview, download, delete, bad input."""

import io
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as webapp  # noqa: E402
from PII_2 import pymupdf  # noqa: E402


@pytest.fixture
def client():
    webapp.app.config["TESTING"] = True
    return webapp.app.test_client()


def _pdf_bytes():
    doc = pymupdf.open()
    for i in range(2):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i + 1}. Customer John Smith, phone 212-555-0198.")
    return doc.tobytes()


def test_pdf_roundtrip(client):
    res = client.post("/api/redact", data={"file": (io.BytesIO(_pdf_bytes()), "bill.pdf")},
                      content_type="multipart/form-data")
    assert res.status_code == 200, res.json
    data = res.json
    assert data["pages"] == 2 and data["redactions"] >= 2
    assert data["download_name"] == "bill_redacted.pdf"

    for side in ("original", "redacted"):
        img = client.get(f"/api/preview/{data['job']}/{side}/1")
        assert img.status_code == 200 and img.data[:4] == b"\x89PNG"

    out = client.get(f"/api/download/{data['job']}")
    assert out.status_code == 200
    with pymupdf.open(stream=out.data, filetype="pdf") as d:
        text = "".join(p.get_text() for p in d)
    assert "John Smith" not in text and "212-555-0198" not in text and "Page 2." in text

    assert client.post(f"/api/delete/{data['job']}").status_code == 200
    assert client.get(f"/api/download/{data['job']}").status_code == 404


def test_text_preview(client):
    res = client.post("/api/redact", data={"file": (io.BytesIO(b"Mail john.smith@example.com today"), "n.txt")},
                      content_type="multipart/form-data")
    job = res.json["job"]
    red = client.get(f"/api/text/{job}/redacted").json["text"]
    assert "john.smith@example.com" not in red and "[REDACTED]" in red


def test_rejects_fake_pdf(client):
    res = client.post("/api/redact", data={"file": (io.BytesIO(b"not a pdf"), "x.pdf")},
                      content_type="multipart/form-data")
    assert res.status_code == 400


def test_rejects_unknown_type(client):
    res = client.post("/api/redact", data={"file": (io.BytesIO(b"MZ"), "x.exe")},
                      content_type="multipart/form-data")
    assert res.status_code == 400


def test_security_headers(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "default-src 'self'" in res.headers["Content-Security-Policy"]
    assert res.headers["Cache-Control"] == "no-store"
