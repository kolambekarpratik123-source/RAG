"""Page-aware text extraction and recursive, sentence-aware chunking."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import PII_2 as engine

from core.llm_providers import split_sentences
from core.security import injection_flagged


@dataclass
class Chunk:
    id: str
    text: str
    doc_id: str
    doc_name: str
    collection_id: str
    page_number: int
    chunk_index: int
    is_redacted: bool
    injection_flagged: bool

    def metadata(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in ("id", "text")}


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Return [(1-based page, text)]. Formats without pages come back as page 1."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        with engine.pymupdf.open(path) as doc:
            pages = [(p.number + 1, p.get_text("text", sort=True)) for p in doc]
            if any(not t.strip() for _, t in pages) and engine.TESSERACT_CMD:
                pages = [(n, t if t.strip() else _ocr_page(doc[n - 1])) for n, t in pages]
            return pages
    if ext == ".docx":
        from docx import Document
        from docx.oxml.ns import qn

        lines = []
        for block in Document(str(path)).element.body.iterchildren():
            if block.tag == qn("w:p"):
                lines.append("".join(t.text or "" for t in block.iter(qn("w:t"))))
            elif block.tag == qn("w:tbl"):
                for row in block.iter(qn("w:tr")):
                    lines.append(" | ".join("".join(t.text or "" for t in c.iter(qn("w:t")))
                                            for c in row.iter(qn("w:tc"))))
        return [(1, "\n\n".join(x for x in lines if x.strip()))]
    if ext in {".txt", ".md", ".csv"}:
        return [(1, engine._read_text(str(path))[0])]
    if ext in {".png", ".jpg", ".jpeg"}:
        engine._require_tesseract("Reading text from an image")
        return [(1, engine.pytesseract.image_to_string(engine._imread(str(path))))]
    raise ValueError(f"Unsupported file type: {ext}")


def _ocr_page(page) -> str:
    """Text of a scanned page. Called on already-redacted pages, so the boxes are burned in."""
    from PIL import Image

    pix = page.get_pixmap(dpi=200, alpha=False)
    return engine.pytesseract.image_to_string(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))


def _units(text: str, size: int) -> list[str]:
    """Break text into pieces no longer than size: paragraph, then sentence, then word, then hard cut."""
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        for sentence in split_sentences(para):
            if len(sentence) <= size:
                out.append(sentence)
                continue
            line = ""
            for word in sentence.split():
                while len(word) > size:
                    if line:
                        out.append(line)
                        line = ""
                    out.append(word[:size])
                    word = word[size:]
                if line and len(line) + 1 + len(word) > size:
                    out.append(line)
                    line = word
                else:
                    line = f"{line} {word}".strip()
            if line:
                out.append(line)
    return out


def split_text(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    """Pack whole sentences into chunks of at most size chars, repeating up to overlap chars of them."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be between 0 and size")
    chunks: list[str] = []
    current: list[str] = []
    for unit in _units(text, size):
        if current and len(" ".join(current + [unit])) > size:
            chunks.append(" ".join(current))
            tail: list[str] = []
            for prev in reversed(current):
                if len(" ".join([prev] + tail)) > overlap or len(" ".join([prev] + tail + [unit])) > size:
                    break
                tail.insert(0, prev)
            current = tail
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(pages: list[tuple[int, str]], doc_id: str, doc_name: str, collection_id: str,
                 is_redacted: bool, size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page, text in pages:
        for piece in split_text(text, size, overlap):
            i = len(chunks)
            chunks.append(Chunk(f"{doc_id}:{i}", piece, doc_id, doc_name, collection_id, page, i,
                                is_redacted, injection_flagged(piece)))
    return chunks
