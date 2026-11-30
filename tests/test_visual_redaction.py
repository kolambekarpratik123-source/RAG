"""Lookalikes of the two reported leaks: a resume and an admit card. All details are made up."""
import io

import cv2
import numpy as np
import pytest
from docx import Document
from docx.shared import Inches

import PII_2 as engine
from core.visual_redaction import find_codes, find_photos, labelled_values

pymupdf = engine.pymupdf
needs_ocr = pytest.mark.skipif(not engine.TESSERACT_CMD, reason="Tesseract not installed")


def portrait(w=240, h=300):
    """A passport-style picture: red backdrop, skin-toned head, white shirt, a little noise."""
    img = np.full((h, w, 3), (40, 40, 190), np.uint8)
    cv2.rectangle(img, (w // 6, int(h * .68)), (w - w // 6, h), (225, 225, 225), -1)
    cv2.ellipse(img, (w // 2, int(h * .42)), (w // 4, h // 4), 0, 0, 360, (120, 160, 205), -1)
    cv2.ellipse(img, (w // 2, int(h * .25)), (w // 4, h // 9), 0, 0, 360, (25, 25, 25), -1)
    ramp = np.linspace(-25, 25, w)[None, :, None]
    return np.clip(img + ramp + np.random.default_rng(0).normal(0, 6, img.shape), 0, 255).astype(np.uint8)


def bars(w=300, h=60):
    rng, img, x = np.random.default_rng(1), np.full((h, w, 3), 255, np.uint8), 4
    while x < w - 8:
        bar = int(rng.integers(2, 6))
        img[:, x:x + bar] = 0
        x += bar + int(rng.integers(2, 6))
    return img


def png(img):
    return cv2.imencode(".png", img)[1].tobytes()


def admit_card(path, vector_code=False):
    doc = pymupdf.open()
    page = doc.new_page(width=842, height=595)
    page.draw_rect(pymupdf.Rect(50, 90, 640, 200))
    for x, y, t in ((60, 60, "SAMPLE STATE UNIVERSITY"), (330, 60, "ADMIT CARD FOR THE EXAMINATION"),
                    (60, 110, "Seat No."), (130, 110, "31764205"), (360, 110, "Perm Reg No."), (440, 110, "19087005512"),
                    (60, 130, "Name"), (130, 130, "ROHIT SANJAY PATIL"), (360, 130, "Mother"), (440, 130, "KAVERI"),
                    (60, 150, "Department"), (130, 150, "Department of Technology"),
                    (60, 180, "Subject Name"), (160, 180, "Research Paper")):
        page.insert_text((x, y), t, fontsize=10)
    page.insert_image(pymupdf.Rect(680, 120, 760, 220), stream=png(portrait()))
    if vector_code:
        x, rng = 680.0, np.random.default_rng(2)
        while x < 800:
            w = float(rng.integers(1, 3))
            page.draw_rect(pymupdf.Rect(x, 40, x + w, 62), color=None, fill=(0, 0, 0))
            x += w + float(rng.integers(1, 3))
    else:
        page.insert_image(pymupdf.Rect(680, 40, 800, 64), stream=png(bars()))
    page.insert_text((715, 73), "260477130", fontsize=8)
    doc.save(path)


def render(path, dpi=150):
    with pymupdf.open(path) as d:
        p = d[0].get_pixmap(dpi=dpi, alpha=False)
        return np.frombuffer(p.samples, np.uint8).reshape(p.height, p.width, 3)


def area(img, x0, y0, x1, y1, dpi=150):
    s = dpi / 72
    return img[int(y0 * s):int(y1 * s), int(x0 * s):int(x1 * s)]


@needs_ocr
@pytest.mark.parametrize("vector_code", [False, True])
def test_admit_card(tmp_path, vector_code):
    src, dst = tmp_path / "a.pdf", tmp_path / "b.pdf"
    admit_card(src, vector_code)
    report = engine.redact_pdf_file(str(src), str(dst))
    with pymupdf.open(dst) as d:
        text = d[0].get_text()
        for info in d[0].get_images(full=True):  # the picture data itself must be gone, not just covered
            pix = pymupdf.Pixmap(d, info[0])
            assert np.frombuffer(pix.samples, np.uint8).max() < 10 or np.frombuffer(pix.samples, np.uint8).min() > 245
    for secret in ("31764205", "19087005512", "ROHIT", "SANJAY", "PATIL", "KAVERI", "260477130"):
        assert secret not in text, secret
    for kept in ("Seat No.", "Department of Technology", "Research Paper", "ADMIT CARD"):
        assert kept in text, kept
    img = render(dst)
    assert area(img, 684, 124, 756, 216).max() < 10, "photo still visible"
    assert area(img, 686, 44, 794, 60).max() < 10, "barcode still visible"
    assert report["visual"]["PICTURE"] >= 1


@needs_ocr
def test_scanned_admit_card(tmp_path):
    clean, src, dst = tmp_path / "c.pdf", tmp_path / "a.pdf", tmp_path / "b.pdf"
    admit_card(clean)
    doc = pymupdf.open()
    page = doc.new_page(width=842, height=595)
    page.insert_image(page.rect, stream=png(render(clean, 300)[:, :, ::-1]))
    doc.save(src)
    engine.redact_pdf_file(str(src), str(dst))
    img = render(dst)
    assert (area(img, 690, 130, 750, 210) < 10).mean() > 0.98, "photo still visible"
    assert (area(img, 690, 46, 790, 58) < 10).mean() > 0.98, "barcode still visible"
    import pytesseract
    seen = pytesseract.image_to_string(render(dst, 300))
    for secret in ("31764205", "19087005512", "ROHIT", "PATIL", "KAVERI", "260477130"):
        assert secret not in seen, secret
    assert "Department" in seen


@needs_ocr
def test_admit_card_as_an_image(tmp_path):
    clean, src, dst = tmp_path / "c.pdf", tmp_path / "a.png", tmp_path / "b.png"
    admit_card(clean)
    src.write_bytes(png(render(clean, 200)[:, :, ::-1]))
    report = engine.redact_image_file(str(src), str(dst))
    out = cv2.imread(str(dst))
    assert (area(out, 690, 130, 750, 210, 200) < 10).mean() > 0.98
    assert (area(out, 690, 46, 790, 58, 200) < 10).mean() > 0.98
    assert report["visual"]["PICTURE"] >= 1 and report["visual"]["CODE"] >= 1


def test_resume_profile_links(tmp_path):
    src, dst = tmp_path / "a.pdf", tmp_path / "b.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Pune | linkedin.com/in/rohitpatil0999 | github.com/rohit-p | Data Analytics")
    page.insert_text((72, 100), "See python.org and https://pandas.pydata.org/docs for the tools.")
    for y, uri in ((60, "https://www.linkedin.com/in/rohitpatil0999"), (90, "https://pandas.pydata.org/docs")):
        page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(72, y, 300, y + 14), "uri": uri})
    doc.save(src)
    engine.redact_pdf_file(str(src), str(dst))
    with pymupdf.open(dst) as d:
        text, links = d[0].get_text(), [x["uri"] for x in d[0].get_links()]
    assert "rohit" not in text and "linkedin" not in text
    assert "Data Analytics" in text and "pandas.pydata.org" in text
    assert links == ["https://pandas.pydata.org/docs"]
    raw = dst.read_bytes()
    assert b"rohitpatil" not in raw


@pytest.mark.parametrize("text", ["https://www.linkedin.com/in/a-b-12/", "x.com/some_one", "instagram.com/me.too",
                                  "https://github.com/me/repo", "t.me/someone", "medium.com/@writer", "wa.me/919876543210"])
def test_profile_links_in_text(text):
    assert text not in engine.redact_string(f"Profile {text} here.")[0]


@pytest.mark.parametrize("text", ["Read docs at https://docs.python.org/3/ today.", "We use github.com for code.",
                                  "The LinkedIn campaign did well."])
def test_ordinary_links_stay(text):
    assert engine.redact_string(text)[0] == text


@pytest.mark.parametrize("line,value", [
    ("Seat No. 31764299", "31764299"), ("PRN: 1032210456", "1032210456"), ("Roll Number 21CS1045", "21CS1045"),
    ("Enrollment No : EN/2021/0456", "EN/2021/0456"), ("Name ROHIT DESAI Mother KAVERI", "KAVERI"),
    ("Mother's Name: Kaveri", "Kaveri"), ("Father Name - RAMESH KUMAR", "RAMESH KUMAR")])
def test_labelled_values(line, value):
    assert value in [line[a:b] for a, b, _ in labelled_values(line)]


@pytest.mark.parametrize("line", ["Subject Name Research Paper", "Mother Tongue Marathi", "Seat No. Name",
                                  "The name of the course is Statistics", "Name Mother", "Serial number of the page"])
def test_labels_without_values(line):
    assert labelled_values(line) == []


def test_text_tables_and_charts_are_not_photos_or_codes():
    img = np.full((1100, 850, 3), 255, np.uint8)
    for y in range(60, 600, 24):
        cv2.putText(img, "The quick brown fox jumps over the lazy dog 1234567", (40, y), 0, 0.7, (0, 0, 0), 2)
    for x in range(40, 800, 95):
        cv2.line(img, (x, 650), (x, 800), (0, 0, 0), 2)
    for y in range(650, 801, 25):
        cv2.line(img, (40, y), (800, y), (0, 0, 0), 2)
    cv2.rectangle(img, (40, 860), (800, 920), (150, 60, 20), -1)
    assert find_photos(img) == [] and find_codes(img) == []


def test_qr_code():
    code = cv2.QRCodeEncoder_create().encode("made-up-id-12345")
    code = cv2.resize(code, (200, 200), interpolation=cv2.INTER_NEAREST)
    img = np.full((800, 800), 255, np.uint8)
    img[300:500, 300:500] = code
    boxes = find_codes(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    assert any(x <= 320 and y <= 320 and x + w >= 480 and y + h >= 480 for x, y, w, h in boxes)


def test_pictures_in_word_files(tmp_path):
    src, dst = tmp_path / "a.docx", tmp_path / "b.docx"
    d = Document()
    d.add_paragraph("The budget is fine.")
    d.add_picture(io.BytesIO(png(portrait())), width=Inches(1))
    d.save(src)
    report = engine.redact_docx_file(str(src), str(dst))
    parts = [p for p in Document(dst).part.package.iter_parts() if p.content_type.startswith("image/")]
    assert parts and all(cv2.imdecode(np.frombuffer(p.blob, np.uint8), 1).max() == 0 for p in parts)
    assert report["visual"]["PICTURE"] >= 1 and not report["warnings"]


def test_rotated_page(tmp_path):
    src, dst = tmp_path / "a.pdf", tmp_path / "b.pdf"
    admit_card(src)
    with pymupdf.open(src) as d:
        d[0].set_rotation(90)
        d.save(tmp_path / "r.pdf")
    if not engine.TESSERACT_CMD:
        pytest.skip("Tesseract not installed")
    engine.redact_pdf_file(str(tmp_path / "r.pdf"), str(dst))
    with pymupdf.open(dst) as d:
        d[0].set_rotation(0)
        d.save(tmp_path / "back.pdf")
    img = render(tmp_path / "back.pdf")
    assert area(img, 684, 124, 756, 216).max() < 10
    with pymupdf.open(dst) as d:
        assert "KAVERI" not in d[0].get_text() and "31764205" not in d[0].get_text()


def test_can_be_switched_off(monkeypatch, tmp_path):
    monkeypatch.setattr(engine, "VISUAL", False)
    src, dst = tmp_path / "a.docx", tmp_path / "b.docx"
    d = Document()
    d.add_picture(io.BytesIO(png(portrait())))
    d.save(src)
    assert engine.redact_docx_file(str(src), str(dst))["warnings"]
