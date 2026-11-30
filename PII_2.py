"""PII redaction for PDF, text/Word and image files.

The design rule here is "fail closed": if a page or file can't be read
properly (no OCR available, unknown encoding, etc.), raise an error or
over-redact instead of quietly saving a file that still contains PII.

Each redact_* function returns a report dict:
    {"redactions": <int>, "warnings": [<str>, ...]}
"""

import argparse
import os
import re
import shutil
import sys
from functools import lru_cache

import cv2
import numpy as np
import pytesseract
from docx import Document
from docx.oxml.ns import qn
from lxml import etree

try:
    import pymupdf  # PyMuPDF >= 1.24
except ImportError:  # older PyMuPDF only ships the "fitz" name
    import fitz as pymupdf

# ---------------------------------------------------------------------------
# Settings (override with environment variables instead of editing code)
# ---------------------------------------------------------------------------

# Presidio confidence below this is ignored. Kept low on purpose: a missed
# piece of PII is worse than an extra black box.
SCORE_THRESHOLD = float(os.environ.get("PII_SCORE_THRESHOLD", "0.3"))
# OCR words below this confidence are "uncertain" (see _ocr_redaction_boxes).
OCR_CONFIDENCE = float(os.environ.get("PII_OCR_CONFIDENCE", "60"))
# Resolution used when OCR-ing PDF pages.
PDF_OCR_DPI = int(os.environ.get("PII_PDF_OCR_DPI", "300"))
SPACY_MODEL = os.environ.get("PII_SPACY_MODEL", "en_core_web_lg")
# Entity types we don't treat as PII. Company names and plain web addresses
# are not personal data, and redacting them broke links and made documents
# hard to read. Emails are still caught (EMAIL_ADDRESS). Comma-separated.
IGNORE_ENTITIES = {e.strip() for e in os.environ.get(
    "PII_IGNORE_ENTITIES", "ORGANIZATION,URL").split(",") if e.strip()}
# Corrections for names in capitals, Indian addresses, UPI IDs and durations
# (core/detection_refiner.py). Set PII_REFINE=0 to turn them off.
REFINE = os.environ.get("PII_REFINE", "1") != "0"
# Black out pictures, barcodes, QR codes and labelled form values such as
# "Seat No." or "Mother" (core/visual_redaction.py). PII_VISUAL=0 turns it off.
VISUAL = os.environ.get("PII_VISUAL", "1") != "0"
REDACTION_MARK = "[REDACTED]"


def _find_tesseract():
    """Return a path to tesseract, or None if it isn't installed."""
    candidates = [
        os.environ.get("TESSERACT_CMD"),
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


TESSERACT_CMD = _find_tesseract()
if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


def _require_tesseract(what):
    if not TESSERACT_CMD:
        raise RuntimeError(
            f"{what} needs OCR, but Tesseract was not found. Install it or set "
            "the TESSERACT_CMD environment variable. Refusing to save an "
            "unredacted file."
        )


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_analyzer():
    """Build the Presidio analyzer once, on first use (it is slow to load)."""
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    nlp_engine = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": SPACY_MODEL}],
    }).create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])

    # Indian ID recognizers ship with Presidio but are NOT loaded by default.
    try:
        from presidio_analyzer.predefined_recognizers import (
            InAadhaarRecognizer, InPanRecognizer, InPassportRecognizer,
            InVoterRecognizer, InVehicleRegistrationRecognizer,
        )
        for rec in (InAadhaarRecognizer, InPanRecognizer, InPassportRecognizer,
                    InVoterRecognizer, InVehicleRegistrationRecognizer):
            analyzer.registry.add_recognizer(rec())
    except ImportError:
        pass  # older Presidio without these recognizers
    return analyzer


def find_pii_spans(text):
    """Return sorted, non-overlapping (start, end) spans of PII in text.

    Presidio often returns overlapping hits (e.g. an email that is also a
    URL). Merging them first stops the offsets from going stale while we
    replace text.
    """
    if not text or not text.strip():
        return []
    results = get_analyzer().analyze(
        text=text, language="en", score_threshold=SCORE_THRESHOLD)
    if REFINE:
        from core.detection_refiner import refine
        results = refine(text, results, lambda t: get_analyzer().analyze(
            text=t, language="en", score_threshold=SCORE_THRESHOLD))
    return merge_spans((r.start, r.end) for r in results
                       if r.entity_type not in IGNORE_ENTITIES
                       and not (r.entity_type == "DATE_TIME"
                                and not _looks_like_date(text[r.start:r.end])))


_MONTHS = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", re.I)


def _looks_like_date(s):
    """Dates of birth etc. have digits or a month name. Phrases like
    "six weeks" or "today" are tagged DATE_TIME too, but aren't PII."""
    return bool(re.search(r"\d", s) or _MONTHS.search(s))


def merge_spans(spans):
    merged = []
    for start, end in sorted(spans):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [tuple(s) for s in merged]


def redact_string(text, spans=None):
    """Replace each PII span with REDACTION_MARK. Returns (new_text, count)."""
    spans = find_pii_spans(text) if spans is None else merge_spans(spans)
    out, pos = [], 0
    for start, end in spans:
        out.append(text[pos:start])
        out.append(REDACTION_MARK)
        pos = end
    out.append(text[pos:])
    return "".join(out), len(spans)


def _contains_pii(text):
    return bool(find_pii_spans(text))


# ---------------------------------------------------------------------------
# Shared OCR helper (used for images and for scanned PDF pages)
# ---------------------------------------------------------------------------

_RISKY_CHARS = re.compile(r"[0-9@]")


def _ocr_redaction_boxes(image_bgr):
    """OCR an image and return (boxes_to_black_out, warnings).

    Boxes are (x, y, w, h) in image pixels.
    """
    _require_tesseract("This image")
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)

    # Rebuild the text with every word (including low-confidence ones) so
    # Presidio sees the full context. Keep each word's char offsets.
    full_text, word_map, uncertain = "", [], []
    prev_line = None
    for i, word in enumerate(data["text"]):
        if not word or not word.strip():
            continue
        line_key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        if prev_line is not None and line_key != prev_line:
            full_text += "\n"
        elif full_text:
            full_text += " "
        prev_line = line_key
        start = len(full_text)
        full_text += word
        word_map.append((start, len(full_text), i))
        if float(data["conf"][i]) < OCR_CONFIDENCE:
            uncertain.append(i)

    def box(i):
        return (data["left"][i], data["top"][i], data["width"][i], data["height"][i])

    hit = set()
    for start, end in find_pii_spans(full_text):
        for w_start, w_end, i in word_map:
            if w_start < end and w_end > start:
                hit.add(i)

    # Fail closed: an unclear word with digits or "@" could be a phone
    # number, ID or email that OCR garbled, so black it out anyway.
    warnings = []
    risky = [i for i in uncertain if i not in hit and _RISKY_CHARS.search(data["text"][i])]
    hit.update(risky)
    if VISUAL:
        from core.visual_redaction import labelled_word_indexes
        idx = [i for _, _, i in word_map]
        words = [(data["text"][i], data["left"][i], data["top"][i],
                  data["left"][i] + data["width"][i], data["top"][i] + data["height"][i]) for i in idx]
        hit.update(idx[k] for k in labelled_word_indexes(words))
    skipped = len(uncertain) - len([i for i in uncertain if i in hit])
    if risky:
        warnings.append(f"{len(risky)} unclear word(s) with digits or '@' were blacked out as a precaution.")
    if skipped:
        warnings.append(f"{skipped} unclear word(s) could not be checked reliably. Review the output by eye.")
    return [box(i) for i in sorted(hit)], warnings


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------

def _page_text_words(page):
    """Return (text, [(start, end, rect, line_key)]) built from the page's
    words. Words inside form fields are skipped; their values are handled
    separately so the field itself survives."""
    field_rects = [w.rect for w in (page.widgets() or [])]
    words = page.get_text("words", sort=True)
    text, word_map, prev = "", [], None
    for x0, y0, x1, y1, word, block, line, _ in words:
        rect = pymupdf.Rect(x0, y0, x1, y1)
        if any(fr.intersects(rect) for fr in field_rects):
            continue
        if prev is not None:
            text += "\n" if (block, line) != prev else " "
        prev = (block, line)
        start = len(text)
        text += word
        word_map.append((start, len(text), rect, (block, line)))
    return text, word_map


def _span_rects(span, word_map):
    """One box per line for a PII span, so "John Smith" becomes a single
    bar instead of two boxes that give away the word lengths."""
    start, end = span
    lines = {}
    for w_start, w_end, rect, line_key in word_map:
        if w_start < end and w_end > start:
            lines[line_key] = lines[line_key] | rect if line_key in lines else pymupdf.Rect(rect)
    return list(lines.values())


def redact_pdf_file(file_path, output_path):
    _check_paths(file_path, output_path)
    doc = pymupdf.open(file_path)
    if doc.needs_pass:
        raise RuntimeError("This PDF is password-protected. Unlock it first.")

    count, warnings, visual = 0, [], {}
    for page in doc:
        # 1. Text layer: black out the words that overlap a PII span. Working
        #    from word boxes (not search_for) means PII that wraps across a
        #    line is still caught, and unrelated matches elsewhere are not.
        #    Only the characters under the boxes are removed; everything else
        #    on the page (fonts, positions, tables, images) stays as it was.
        text, word_map = _page_text_words(page)
        boxes_on_page = []
        for span in find_pii_spans(text):
            for rect in _span_rects(span, word_map):
                page.add_redact_annot(rect, fill=(0, 0, 0))
                boxes_on_page.append(rect)
            count += 1

        if VISUAL:
            for kind, rect in _visual_rects(page, text, word_map):
                page.add_redact_annot(rect, fill=(0, 0, 0))
                boxes_on_page.append(rect)
                visual[kind] = visual.get(kind, 0) + 1
                count += 1

        # 2. Scanned pages and pages with pictures: OCR the rendered page.
        needs_ocr = len(text.strip()) < 20 or bool(page.get_images(full=True))
        if needs_ocr:
            _require_tesseract(f"Page {page.number + 1} (scanned or contains images)")
            pix = page.get_pixmap(dpi=PDF_OCR_DPI)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
            boxes, ocr_warnings = _ocr_redaction_boxes(img)
            scale = 72.0 / PDF_OCR_DPI
            to_page = page.derotation_matrix  # pixmap is of the rotated page
            for x, y, w, h in boxes:
                r = pymupdf.Rect(x * scale, y * scale, (x + w) * scale, (y + h) * scale) * to_page
                page.add_redact_annot(r, fill=(0, 0, 0))
            count += len(boxes)
            warnings += [f"Page {page.number + 1}: {w}" for w in ocr_warnings]

        # Words that no box touches must not move. (PyMuPDF 2.0 has a bug
        # that shifts the rest of the line left after a redaction.)
        keep = [(w[4], w[0], w[1]) for w in page.get_text("words")
                if not any(pymupdf.Rect(w[:4]).intersects(b) for b in boxes_on_page)]

        # Remove the text under the boxes, and blank the image pixels too.
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS)
        after = {}
        for w in page.get_text("words"):
            after.setdefault(w[4], []).append((w[0], w[1]))
        moved = sum(1 for t, x, y in keep
                    if not any(abs(x - ax) < 1 and abs(y - ay) < 1 for ax, ay in after.get(t, [])))
        if moved:
            warnings.append(
                f"Page {page.number + 1}: {moved} word(s) shifted position after redaction. "
                f"Your PyMuPDF version ({pymupdf.VersionBind}) has a layout bug; "
                "install an older one: pip install \"pymupdf>=1.26,<2\"")
        count += _scrub_page_extras(page)

    warnings += _scrub_pdf_metadata(doc)
    doc.save(output_path, garbage=4, deflate=True, clean=True)
    doc.close()
    print(f"Redacted PDF saved to {output_path}")
    return {"redactions": count, "warnings": warnings, "visual": visual}


def _visual_rects(page, text, word_map):
    """[(kind, rect)] for pictures, codes and labelled values on a PDF page."""
    from core.visual_redaction import find_codes, find_photos, labelled_word_indexes
    found = []
    words = [(text[s:e], r.x0, r.y0, r.x1, r.y1) for s, e, r, _ in word_map]
    for i, kind in labelled_word_indexes(words).items():
        found.append((kind, pymupdf.Rect(words[i][1:])))

    # Pictures placed on the page. A picture that is the whole page (a scan) or
    # has text printed over it is searched for photos instead of blacked out.
    inner = page.rect * page.derotation_matrix
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & inner
        if r.is_empty or r.width < 12 or r.height < 12:
            continue
        over = sum(1 for w in words if r.contains(pymupdf.Point((w[1] + w[3]) / 2, (w[2] + w[4]) / 2)))
        if abs(r) < 0.5 * abs(inner) and over <= 3:
            found.append(("PICTURE", r))

    pix = page.get_pixmap(dpi=150, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_GRAY2BGR)
    scale = 72.0 / 150
    for kind, boxes in (("PICTURE", find_photos(img)), ("CODE", find_codes(img))):
        for x, y, w, h in boxes:
            r = pymupdf.Rect(x * scale, y * scale, (x + w) * scale, (y + h) * scale) * page.derotation_matrix
            if not any(k == kind and o.contains(r) for k, o in found):
                found.append((kind, r))
    return found


def _redact_labelled_value(label, value):
    """Redact a short value (form field, comment) using its label as context.

    A bare "John" is hard to classify; "Full name: John" is not.
    """
    prefix = f"{label}: " if label else ""
    spans = [(max(s, len(prefix)) - len(prefix), e - len(prefix))
             for s, e in find_pii_spans(prefix + value) if e > len(prefix)]
    return redact_string(value, spans) if spans else (value, 0)


def _scrub_page_extras(page):
    """Keep links, form fields and comments so the PDF still works, but strip
    the PII inside them. Returns the number of items redacted."""
    count = 0
    for link in list(page.get_links()):
        uri = link.get("uri") or ""
        if uri.lower().startswith(("mailto:", "tel:")) or (uri and _contains_pii(uri)):
            page.delete_link(link)
            count += 1

    for widget in list(page.widgets() or []):
        value = widget.field_value
        if isinstance(value, str) and value.strip():
            new, n = _redact_labelled_value(widget.field_label or widget.field_name, value)
            if n:
                widget.field_value = new
                widget.update()
                count += n

    annot = page.first_annot
    while annot:
        info = annot.info
        content, n = redact_string(info.get("content") or "")
        subject, m = redact_string(info.get("subject") or "")
        # "title" is the comment author's name, so always clear it.
        annot.set_info(content=content, subject=subject, title="")
        annot.update()
        count += n + m
        annot = annot.next
    return count


def _scrub_pdf_metadata(doc):
    """Returns warnings. Keeps bookmarks and harmless metadata."""
    warnings = []
    meta = dict(doc.metadata or {})
    meta["author"] = ""
    for key in ("title", "subject", "keywords"):
        meta[key] = redact_string(meta.get(key) or "")[0]
    doc.set_metadata({k: v for k, v in meta.items() if k not in ("format", "encryption")})
    doc.del_xml_metadata()     # XMP repeats author etc.; nothing visible depends on it

    toc = doc.get_toc(simple=False)
    if toc:
        for entry in toc:
            entry[1] = redact_string(entry[1])[0]
        doc.set_toc(toc)

    names = list(doc.embfile_names())
    for name in names:
        doc.embfile_del(name)  # can't safely redact inside attachments
    if names:
        warnings.append(f"Removed {len(names)} attached file(s) inside the PDF; they could not be checked.")
    return warnings


# ---------------------------------------------------------------------------
# Text and Word
# ---------------------------------------------------------------------------

def _read_text(file_path):
    """Read a text file, keeping track of its encoding (Notepad often uses UTF-16)."""
    raw = open(file_path, "rb").read()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig"), "utf-8-sig"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace"), "cp1252"


def redact_text_file(file_path, output_path):
    _check_paths(file_path, output_path)
    if file_path.lower().endswith(".docx"):
        return redact_docx_file(file_path, output_path)

    text, encoding = _read_text(file_path)
    redacted, count = redact_string(text)
    with open(output_path, "w", encoding=encoding, newline="") as f:
        f.write(redacted)
    print(f"Redacted text file saved to {output_path}")
    return {"redactions": count, "warnings": []}


_TEXT_TAGS = {qn("w:t"), qn("w:delText"), qn("w:instrText")}
_BREAK_TAGS = {qn("w:tab"), qn("w:br"), qn("w:cr")}
_P = qn("w:p")


def _redact_paragraph(p):
    """Redact one <w:p>, editing its text nodes in place so formatting stays.

    Text nodes are gathered across runs, hyperlinks, fields and tracked
    deletions. Nested paragraphs (text boxes) are handled on their own.
    """
    pieces, text = [], ""
    for el in p.iter():
        if el is not p and el.tag == _P:
            continue
        owner = next(el.iterancestors(_P), None)
        if owner is not p:
            continue
        if el.tag in _TEXT_TAGS and el.text:
            pieces.append((len(text), len(text) + len(el.text), el))
            text += el.text
        elif el.tag in _BREAK_TAGS:
            text += " "  # keep words apart without mapping to a node

    spans = find_pii_spans(text)
    if not spans:
        return 0
    for n_start, n_end, el in pieces:
        new = []
        for g in range(n_start, n_end):
            span = next((s for s in spans if s[0] <= g < s[1]), None)
            if span is None:
                new.append(text[g])
            elif g == span[0]:
                new.append(REDACTION_MARK)  # one mark per span; rest dropped
        el.text = "".join(new)
        el.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    return len(spans)


def _redact_xml_tree(root):
    return sum(_redact_paragraph(p) for p in list(root.iter(_P)))


def redact_docx_file(file_path, output_path):
    """Redact a .docx and save it as a real .docx (body, tables, headers,
    footers, footnotes, comments, text boxes, tracked changes)."""
    doc = Document(file_path)
    count, warnings = 0, []

    for part in doc.part.package.iter_parts():
        name = str(part.partname)
        if not name.startswith("/word/") or "xml" not in part.content_type:
            continue
        if hasattr(part, "_element"):
            count += _redact_xml_tree(part._element)
        else:
            root = etree.fromstring(part.blob)
            n = _redact_xml_tree(root)
            if n:
                part._blob = etree.tostring(root, xml_declaration=True,
                                            encoding="UTF-8", standalone=True)
                count += n
        # Hyperlink targets (e.g. mailto:) live outside the text.
        for rel in getattr(part, "rels", {}).values():
            if rel.is_external and _contains_pii(rel.target_ref):
                rel._target = "#redacted"

    # Document properties: author, last editor, title, etc.
    props = doc.core_properties
    for field in ("author", "last_modified_by", "title", "subject",
                  "keywords", "comments", "category", "identifier"):
        setattr(props, field, "")

    left, blanked = 0, 0
    for part in doc.part.package.iter_parts():
        if not part.content_type.startswith("image/"):
            continue
        new = None
        if VISUAL:
            from core.visual_redaction import blacken_image_bytes
            new = blacken_image_bytes(part.blob, os.path.splitext(str(part.partname))[1].lower())
        if new is None:
            left += 1
        else:
            part._blob = new
            blanked += 1
    count += blanked
    if left:
        warnings.append("This document contains pictures. Text inside pictures is NOT redacted.")

    doc.save(output_path)
    print(f"Redacted Word file saved to {output_path}")
    return {"redactions": count, "warnings": warnings, "visual": {"PICTURE": blanked} if blanked else {}}


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def _imread(path):
    # cv2.imread fails on Windows paths with non-ASCII characters.
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    return image


def _imwrite(path, image):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"Could not write image as {ext}")
    buf.tofile(path)  # re-encoding also drops EXIF (GPS, camera, etc.)


def redact_image_file(file_path, output_path):
    _check_paths(file_path, output_path)
    image = _imread(file_path)
    boxes, warnings = _ocr_redaction_boxes(image)
    visual = {}
    if VISUAL:
        from core.visual_redaction import find_codes, find_photos
        for kind, extra in (("PICTURE", find_photos(image)), ("CODE", find_codes(image))):
            if extra:
                visual[kind] = len(extra)
                boxes = boxes + extra
        if "PICTURE" not in visual:
            warnings.append("No photo was found on this image. Faces that fill the image or have no clear "
                            "border are not detected, so check it by eye.")
    for x, y, w, h in boxes:
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 0), -1)
    _imwrite(output_path, image)
    if not boxes:
        warnings.append("No PII found. If the image has text, check that OCR could read it.")
    print(f"Redacted image saved to {output_path}")
    return {"redactions": len(boxes), "warnings": warnings, "visual": visual}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _check_paths(file_path, output_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)
    if os.path.abspath(file_path) == os.path.abspath(output_path):
        raise ValueError("Output must be a different file from the input.")


def redact_file(file_path, output_path):
    """Pick the right redactor from the file extension."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return redact_pdf_file(file_path, output_path)
    if ext in (".txt", ".docx", ".csv", ".log", ".md"):
        return redact_text_file(file_path, output_path)
    if ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        return redact_image_file(file_path, output_path)
    raise ValueError(f"Unsupported file type: {ext}")


def default_output_path(file_path):
    base, ext = os.path.splitext(file_path)
    return f"{base}_redacted{ext}"


def main():
    parser = argparse.ArgumentParser(description="Redact PII from a PDF, text, Word or image file.")
    parser.add_argument("input", nargs="?", help="file to redact")
    parser.add_argument("-o", "--output", help="where to save (default: <name>_redacted.<ext>)")
    args = parser.parse_args()

    file_path = args.input or input("Enter the file path: ").strip().strip('"')
    output_path = args.output or default_output_path(file_path)
    try:
        report = redact_file(file_path, output_path)
    except Exception as e:
        print(f"Redaction failed: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"{report['redactions']} item(s) redacted.")
    for w in report["warnings"]:
        print(f"WARNING: {w}")


if __name__ == "__main__":
    main()
