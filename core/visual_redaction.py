"""Find photos, barcodes, QR codes and labelled form values. No model download needed.

This is not face recognition. Embedded pictures are treated as photos, and on scans a photo is
found as a solid, mid-toned patch on a light page.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

_WORK_SIDE = 1600

# --- labelled values ---------------------------------------------------------

_ID_LABEL = (r"(?:(?:seat|roll|prn|p\.?r\.?n\.?|perm(?:anent)?\.?\s+reg(?:istration|n)?\.?|reg(?:istration|n|d)?\.?|"
             r"enrol(?:l)?ment|application|admit\s+card|hall\s+ticket|student|candidate|employee|emp|customer|account|"
             r"a/c|member(?:ship)?|patient|policy|certificate|receipt|serial|uan|abc|apaar|eligibility)"
             r"(?:\s*(?:no|number|num|id)\b\.?)+|prn|uhid|mrn)")
_ID_VALUE = re.compile(rf"(?<![A-Za-z]){_ID_LABEL}\s*[:#.=-]*\s*((?=[A-Za-z0-9/-]*\d[A-Za-z0-9/-]*\d[A-Za-z0-9/-]*\d)"
                       r"[A-Za-z0-9][A-Za-z0-9/-]{3,24})", re.I)
_PERSON_LABEL = (r"(?:(?:candidate|student|applicant|employee|patient|customer|father|mother|guardian|husband|wife|spouse|"
                 r"nominee|parent)(?:['’]?s)?(?:\s+(?:full\s+)?name)?|(?:full|first|middle|last)\s+name|surname|"
                 r"(?<!subject )(?<!course )(?<!file )(?<!user )(?<!product )(?<!company )(?<!project )name)")
_NOT_NAMES = {"NAME", "MOTHER", "FATHER", "SEAT", "NO", "ID", "DATE", "PERM", "REG", "PRN", "CENTRE", "CENTER", "CODE",
              "DEPARTMENT", "SUBJECT", "INTERNAL", "EXTERNAL", "SIGNATURE", "NUMBER", "ADDRESS", "COURSE", "AND", "OF",
              "OR", "TYPE", "AGE", "SEX", "GENDER", "EMAIL", "PHONE", "MOBILE", "DETAILS", "STATUS", "THE", "IS"}
_PERSON_VALUE = re.compile(rf"(?<![A-Za-z])(?i:{_PERSON_LABEL})(\s*[:=-]\s*|\s+)"
                           r"([A-Z][A-Za-z.'’]*(?:\s+[A-Z][A-Za-z.'’]*){0,4})")


def labelled_values(line: str) -> list[tuple[int, int, str]]:
    """(start, end, kind) for values that follow a label such as "Seat No." or "Mother" on one line."""
    found = [(m.start(1), m.end(1), "ID_NUMBER") for m in _ID_VALUE.finditer(line)]
    pos = 0
    while m := _PERSON_VALUE.search(line, pos):
        pos = m.start(2)  # the next label may sit right after this value
        explicit = re.search(r"[:=-]", m.group(1))
        start = end = None
        for w in re.finditer(r"\S+", m.group(2)):
            bare = w.group().strip(".'’").upper()
            # Without a colon only capitals count: "Mother KAVERI", but not "Mother Tongue".
            if bare in _NOT_NAMES or not (explicit or w.group().isupper()):
                break
            start = m.start(2) + w.start() if start is None else start
            end = pos = m.start(2) + w.end()
        if start is not None and end - start >= 2:
            found.append((start, end, "NAME_FIELD"))
    return found


def labelled_word_indexes(words: list[tuple[str, float, float, float, float]]) -> dict[int, str]:
    """words: (text, x0, y0, x1, y1). Rebuild visual rows, so a table cell's label and value meet."""
    rows: list[list[int]] = []
    for i in sorted(range(len(words)), key=lambda k: (words[k][2] + words[k][4]) / 2):
        _, _, y0, _, y1 = words[i]
        mid = (y0 + y1) / 2
        if rows:
            ref = words[rows[-1][0]]
            if abs(mid - (ref[2] + ref[4]) / 2) <= 0.5 * min(y1 - y0, ref[4] - ref[2]):
                rows[-1].append(i)
                continue
        rows.append([i])
    hits: dict[int, str] = {}
    for row in rows:
        row.sort(key=lambda k: words[k][1])
        line, offsets = "", []
        for i in row:
            line += " " if line else ""
            offsets.append((len(line), len(line) + len(words[i][0]), i))
            line += words[i][0]
        for start, end, kind in labelled_values(line):
            for a, b, i in offsets:
                if a < end and b > start:
                    hits[i] = kind
    return hits


# --- pictures ----------------------------------------------------------------

def _shrink(image: np.ndarray) -> tuple[np.ndarray, float]:
    scale = min(1.0, _WORK_SIDE / max(image.shape[:2]))
    return (cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image), scale


def _components(mask):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [tuple(int(v) for v in stats[i]) for i in range(1, n)]


def find_photos(image_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """(x, y, w, h) of solid mid-toned patches, such as a pasted portrait on a scanned form."""
    img, scale = _shrink(image_bgr)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
    solid = ((gray < 225) | (sat > 60)).astype(np.uint8)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    core = solid.copy()
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    out, (H, W) = [], gray.shape
    for x, y, w, h, area in _components(solid):
        if w < 55 or h < 55 or w * h > 0.5 * W * H or not 0.3 < w / h < 3.5:
            continue
        # Blurred text joins into patches too, but mostly by closing gaps. A photo is solid to begin with.
        if area < 0.45 * w * h or core[y:y + h, x:x + w].mean() < 0.55:
            continue
        patch = gray[y:y + h, x:x + w]
        levels = (np.histogram(patch, 64, (0, 256))[0] > 0.002 * patch.size).sum()
        mid = ((patch > 40) & (patch < 215)).mean()
        if levels >= 14 and mid > 0.2 and patch.std() > 12:
            pad = 6
            out.append(tuple(int(v / scale) for v in (max(0, x - pad), max(0, y - pad), w + 2 * pad, h + 2 * pad)))
    return out


def _runs(flags) -> list[tuple[int, int]]:
    edge = np.flatnonzero(np.diff(np.concatenate(([0], flags.astype(int), [0]))))
    return list(zip(edge[::2].tolist(), edge[1::2].tolist()))


def _is_bars(band: np.ndarray) -> bool:
    """Bars repeat exactly from row to row. Text and table rules do not."""
    top, mid, low = band[0], band[len(band) // 2], band[-1]
    if min(r.std() for r in (top, mid, low)) < 30:
        return False
    alike = min(np.corrcoef(top, mid)[0, 1], np.corrcoef(mid, low)[0, 1], np.corrcoef(top, low)[0, 1])
    edges = int((np.diff((mid > mid.mean()).astype(int)) != 0).sum())
    return alike > 0.93 and edges >= 20


def find_codes(image_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """(x, y, w, h) of barcodes and QR codes, including the number printed under a barcode."""
    img, scale = _shrink(image_bgr)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    boxes = []
    diff = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)) - np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    mask = (cv2.blur(np.clip(diff, 0, 255), (9, 5)) > 45).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 21), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 25), np.uint8))
    for x, y, w, h, _ in _components(mask):
        if w < 50 or h < 12 or w / h < 1.1:
            continue
        band = gray[y + int(h * 0.2):y + int(h * 0.8) + 1, x:x + w].astype(float)
        steady = cv2.blur((band.std(0) < 22).astype(np.float32).reshape(1, -1), (15, 1))[0] > 0.8
        for a, b in _runs(steady):  # a run of columns that look the same all the way down
            if b - a >= 50 and _is_bars(band[:, a:b]):
                boxes.append((x + a - 14, y - 6, b - a + 28, int(h * 1.6) + 12))
    detectors = [cv2.QRCodeDetector().detectMulti]
    if hasattr(cv2, "barcode"):
        detectors.append(cv2.barcode.BarcodeDetector().detect)
    for i, detect in enumerate(detectors):
        try:
            found, points = detect(gray)[:2]
        except (cv2.error, ValueError):
            continue
        if found and points is not None:
            for quad in np.array(points).reshape(-1, 4, 2):
                (x0, y0), (x1, y1) = quad.min(0), quad.max(0)
                crop = gray[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1].astype(float)
                if i == 0:
                    real = 30 <= x1 - x0 and 0.6 < (x1 - x0) / max(1, y1 - y0) < 1.6
                else:
                    cut = crop[int(len(crop) * 0.3):max(1, int(len(crop) * 0.7))]
                    real = len(cut) >= 3 and cut.shape[1] >= 30 and _is_bars(cut)
                if real:
                    extra = 0.6 * (y1 - y0) if i else 0
                    boxes.append((x0 - 8, y0 - 8, x1 - x0 + 16, y1 - y0 + 16 + extra))
    out = []
    for x, y, w, h in boxes:
        x0, y0 = max(0, x), max(0, y)
        out.append(tuple(int(v / scale) for v in (x0, y0, min(W, x + w) - x0, min(H, y + h) - y0)))
    return out


def blacken_image_bytes(data: bytes, ext: str) -> bytes | None:
    """The same picture, all black, or None when the format cannot be rewritten."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    ok, buf = cv2.imencode(ext, np.zeros_like(image))
    return buf.tobytes() if ok else None
