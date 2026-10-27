"""Leak tests: build files with known PII, redact them, and check the PII is gone.

Run from the project folder:  python -m pytest tests -v
Needs Tesseract installed for the image and scanned-PDF tests.
"""

import os
import sys

import numpy as np
import pytest
from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import PII_2 as pii  # noqa: E402
from PII_2 import pymupdf  # noqa: E402

NAME = "John Smith"
EMAIL = "john.smith@example.com"
PHONE = "212-555-0198"


def _verhoeff_valid(base11):
    """Append a Verhoeff check digit so the Aadhaar recognizer accepts it."""
    d = [[0,1,2,3,4,5,6,7,8,9],[1,2,3,4,0,6,7,8,9,5],[2,3,4,0,1,7,8,9,5,6],
         [3,4,0,1,2,8,9,5,6,7],[4,0,1,2,3,9,5,6,7,8],[5,9,8,7,6,0,4,3,2,1],
         [6,5,9,8,7,1,0,4,3,2],[7,6,5,9,8,2,1,0,4,3],[8,7,6,5,9,3,2,1,0,4],
         [9,8,7,6,5,4,3,2,1,0]]
    p = [[0,1,2,3,4,5,6,7,8,9],[1,5,7,6,2,8,3,0,9,4],[5,8,0,3,7,9,6,1,4,2],
         [8,9,1,6,0,4,3,5,2,7],[9,4,5,3,1,2,6,8,7,0],[4,2,8,6,5,7,3,9,0,1],
         [2,7,9,3,8,0,6,4,1,5],[7,0,4,6,9,1,3,2,5,8]]
    inv = [0,4,3,2,1,5,6,7,8,9]
    c = 0
    for i, ch in enumerate(reversed(base11)):
        c = d[c][p[(i + 1) % 8][int(ch)]]
    return base11 + str(inv[c])


AADHAAR = _verhoeff_valid("49871234567")


def _assert_clean(text, *secrets):
    for s in secrets:
        assert s not in text, f"leaked: {s!r}"


# --- spans -----------------------------------------------------------------

def test_overlapping_spans_are_merged():
    assert pii.merge_spans([(0, 10), (5, 15), (20, 25), (24, 30)]) == [(0, 15), (20, 30)]


def test_redact_string_with_overlaps_keeps_surrounding_text():
    text = "a b c d e f"
    out, n = pii.redact_string(text, [(2, 5), (4, 7)])
    assert out == "a [REDACTED] e f" and n == 1


# --- text ------------------------------------------------------------------

def test_txt(tmp_path):
    src = tmp_path / "in.txt"
    src.write_text(f"Contact {NAME} at {EMAIL} or {PHONE}. Aadhaar: {AADHAAR}\nThe meeting is about budgets.", encoding="utf-8")
    report = pii.redact_text_file(str(src), str(tmp_path / "out.txt"))
    out = (tmp_path / "out.txt").read_text(encoding="utf-8")
    _assert_clean(out, NAME, EMAIL, PHONE, AADHAAR, "example.com")
    assert "The meeting is about budgets." in out
    assert report["redactions"] >= 4


def test_utf16_notepad_file(tmp_path):
    src = tmp_path / "in.txt"
    src.write_bytes(f"Contact: {EMAIL}".encode("utf-16"))
    pii.redact_text_file(str(src), str(tmp_path / "out.txt"))
    out = (tmp_path / "out.txt").read_bytes().decode("utf-16")
    _assert_clean(out, EMAIL)
    assert out.startswith("Contact: ")


def test_refuses_to_overwrite_input(tmp_path):
    src = tmp_path / "in.txt"
    src.write_text("x")
    with pytest.raises(ValueError):
        pii.redact_text_file(str(src), str(src))


# --- docx ------------------------------------------------------------------

def _add_hyperlink(paragraph, url, text):
    r_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), r_id)
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = text
    r.append(t)
    h.append(r)
    paragraph._p.append(h)


def test_docx_stays_docx_and_covers_tables_headers_links(tmp_path):
    doc = Document()
    doc.core_properties.author = NAME
    doc.sections[0].header.paragraphs[0].text = f"Prepared by {NAME}"
    p = doc.add_paragraph("Call ")
    p.add_run("212-555").bold = True          # phone split across runs
    p.add_run("-0198 today. The weather is fine.")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Email"
    table.cell(0, 1).text = EMAIL
    _add_hyperlink(doc.add_paragraph("Write to "), f"mailto:{EMAIL}", "me")
    src, dst = tmp_path / "in.docx", tmp_path / "out.docx"
    doc.save(src)

    pii.redact_text_file(str(src), str(dst))

    out = Document(dst)  # must open as a real Word file
    import zipfile
    raw = "".join(zipfile.ZipFile(dst).read(n).decode("utf-8", "ignore")
                  for n in zipfile.ZipFile(dst).namelist())
    _assert_clean(raw, NAME, EMAIL, "555-0198", "0198")
    assert "The weather is fine." in out.paragraphs[0].text
    assert out.paragraphs[0].runs[1].bold  # formatting kept


# --- pdf -------------------------------------------------------------------

def _pdf_text(path):
    with pymupdf.open(path) as d:
        return "".join(p.get_text() for p in d)


def test_pdf_text_layer_metadata_and_wrapped_name(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), f"Patient: {NAME}  Phone: {PHONE}")
    page.insert_text((72, 100), "Report written by Dr. Priya")  # name wraps
    page.insert_text((72, 114), "Raman for the clinic.")
    page.insert_text((72, 140), "Smithsonian visit planned.")   # must NOT be hit
    page.add_text_annot((300, 300), f"Note: call {EMAIL}")
    doc.set_metadata({"author": NAME, "title": f"Record of {NAME}"})
    src, dst = tmp_path / "in.pdf", tmp_path / "out.pdf"
    doc.save(src)

    report = pii.redact_pdf_file(str(src), str(dst))

    text = _pdf_text(dst)
    _assert_clean(text, NAME, PHONE, "Priya", "Raman")
    assert "Smithsonian" in text  # old search_for() approach blacked this out
    with pymupdf.open(dst) as d:
        assert not d.metadata.get("author") and NAME not in d.metadata.get("title")
        annots = list(d[0].annots())
        assert annots and EMAIL not in annots[0].info["content"]  # comment kept, PII gone
    raw = open(dst, "rb").read()
    assert EMAIL.encode() not in raw and NAME.encode() not in raw
    assert report["redactions"] >= 3


def test_pdf_layout_and_structure_preserved(tmp_path):
    """Same pages, same positions, forms/bookmarks/links still there, and
    nothing changes visually outside the black boxes."""
    doc = pymupdf.open()
    for n in range(2):
        page = doc.new_page(width=595, height=842)  # A4
        page.draw_rect(pymupdf.Rect(60, 200, 535, 300), color=(0, 0, 0))  # table border
        page.draw_line((60, 250), (535, 250))
        page.insert_text((72, 80), f"Invoice {n + 1}", fontsize=20, fontname="hebo")
        page.insert_text((72, 230), f"Customer: {NAME} paid on time")
        page.insert_text((72, 280), "Total amount due: 4,200")
        page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(72, 320, 200, 335),
                          "uri": "https://example.org/terms"})
    w = pymupdf.Widget()
    w.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
    w.field_name = "full_name"
    w.field_label = "Full name"
    w.field_value = NAME
    w.rect = pymupdf.Rect(72, 400, 300, 420)
    doc[0].add_widget(w)
    doc.set_toc([[1, "Invoice 1", 1], [1, "Invoice 2", 2]])
    src, dst = tmp_path / "in.pdf", tmp_path / "out.pdf"
    doc.save(src)

    pii.redact_pdf_file(str(src), str(dst))

    with pymupdf.open(src) as a, pymupdf.open(dst) as b:
        assert b.page_count == a.page_count
        assert [p.rect for p in b] == [p.rect for p in a]
        assert b.get_toc() == a.get_toc()
        assert [l["uri"] for l in b[0].get_links()] == ["https://example.org/terms"]
        widgets = list(b[0].widgets())
        assert len(widgets) == 1 and NAME not in widgets[0].field_value
        for pa, pb in zip(a, b):
            assert "Total amount due: 4,200" in pb.get_text()
            # untouched words sit at exactly the same position
            wa = {w[4]: w[:4] for w in pa.get_text("words")}
            wb = {w[4]: w[:4] for w in pb.get_text("words")}
            for word in ("Invoice", "Total", "4,200", "paid", "time"):  # "paid" is right after the name
                assert wa[word] == pytest.approx(wb[word], abs=0.01)
            # pixels outside the redacted line are unchanged
            ia = np.frombuffer(pa.get_pixmap(dpi=72).samples, np.uint8).reshape(842, 595, 3).astype(int)
            ib = np.frombuffer(pb.get_pixmap(dpi=72).samples, np.uint8).reshape(842, 595, 3).astype(int)
            diff = np.abs(ia - ib).max(axis=2) > 40
            diff[215:240, :] = False   # the "Customer: John Smith" line
            diff[390:425, :] = False   # the form field
            assert diff.sum() < 20, f"{diff.sum()} pixels changed outside redactions"


def test_durations_are_not_redacted_but_dates_are():
    out, _ = pii.redact_string("Follow up in six weeks. Born on 4 March 1990.")
    assert "six weeks" in out and "1990" not in out


def _text_image(lines, size=(1400, 400)):
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype("DejaVuSans.ttf", 40)
    for i, line in enumerate(lines):
        draw.text((40, 40 + i * 70), line, fill="black", font=font)
    return img


@pytest.mark.skipif(not pii.TESSERACT_CMD, reason="Tesseract not installed")
def test_scanned_pdf_is_ocrd(tmp_path):
    img_path = tmp_path / "scan.png"
    _text_image([f"Name: {NAME}", f"Email: {EMAIL}", "Status: approved"]).save(img_path)
    doc = pymupdf.open()
    page = doc.new_page(width=1400 * 0.5, height=400 * 0.5)
    page.insert_image(page.rect, filename=str(img_path))
    src, dst = tmp_path / "in.pdf", tmp_path / "out.pdf"
    doc.save(src)

    report = pii.redact_pdf_file(str(src), str(dst))
    assert report["redactions"] >= 2

    # Re-OCR the output page: the PII must no longer be readable.
    with pymupdf.open(dst) as d:
        pix = d[0].get_pixmap(dpi=300)
    import pytesseract
    seen = pytesseract.image_to_string(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    _assert_clean(seen, "Smith", EMAIL, "example")
    assert "approved" in seen


# --- image -----------------------------------------------------------------

@pytest.mark.skipif(not pii.TESSERACT_CMD, reason="Tesseract not installed")
def test_image(tmp_path):
    src, dst = tmp_path / "in.png", tmp_path / "out.png"
    _text_image([f"Name: {NAME}", f"Phone: {PHONE}", "Status: approved"]).save(src)
    report = pii.redact_image_file(str(src), str(dst))
    import pytesseract
    seen = pytesseract.image_to_string(Image.open(dst))
    _assert_clean(seen, "Smith", PHONE, "0198")
    assert "approved" in seen
    assert report["redactions"] >= 3
