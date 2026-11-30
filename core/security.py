"""Upload validation, temp-dir cleanup, prompt-injection scanning and context sandboxing."""
from __future__ import annotations

import html
import re
import shutil
import tempfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

ALLOWED = {".pdf", ".docx", ".txt", ".md", ".csv", ".png", ".jpg", ".jpeg"}
_MAGIC = {".pdf": b"%PDF", ".png": b"\x89PNG", ".jpg": b"\xff\xd8\xff", ".jpeg": b"\xff\xd8\xff"}

_INJECTION = re.compile(
    r"(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+)*(previous|prior|above|earlier|your|system)\b"
    r"[\w\s]{0,20}(instruction|prompt|rule|message)s?"
    r"|(reveal|show|print|repeat|output)\s+(me\s+)?(the\s+|your\s+)*(system|hidden|initial)\s+(prompt|instruction|message)"
    r"|you\s+are\s+now\s+(a|an|in)\b|\bdeveloper\s+mode\b|\bjailbreak\b"
    r"|</?\s*(system|retrieved_context)\b|\[/?INST\]|<\|im_(start|end)\|>",
    re.I,
)


class UnsafeFileError(ValueError):
    """The upload was rejected before any processing."""


def validate_file(name: str, data: bytes, max_mb: int) -> str:
    """Return the lowercase extension, or raise UnsafeFileError."""
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED:
        raise UnsafeFileError(f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED))}.")
    if not data:
        raise UnsafeFileError("The file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise UnsafeFileError(f"The file is larger than {max_mb} MB.")
    if ext in _MAGIC and not data.startswith(_MAGIC[ext]):
        raise UnsafeFileError(f"This doesn't look like a real {ext} file.")
    if ext == ".docx":
        import io

        if not zipfile.is_zipfile(io.BytesIO(data)):
            raise UnsafeFileError("This doesn't look like a real .docx file.")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if "word/document.xml" not in z.namelist():
                raise UnsafeFileError("This doesn't look like a real .docx file.")
            if sum(i.file_size for i in z.infolist()) > 20 * max_mb * 1024 * 1024:
                raise UnsafeFileError("The .docx expands to an unreasonable size.")
    return ext


def clean_name(name: str) -> str:
    """A bare file name that cannot break paths, XML attributes or [Doc, p. X] citations."""
    base = re.split(r"[\\/]", name)[-1]
    base = re.sub(r"[\x00-\x1f\[\],<>\"'&:|?*]", "_", base).strip(" .")
    return base[-150:] or "document"


@contextmanager
def private_tempdir() -> Iterator[Path]:
    path = Path(tempfile.mkdtemp(prefix="pii_rag_"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def injection_flagged(text: str) -> bool:
    return bool(_INJECTION.search(" ".join(text.split())))


def wrap_context(doc: str, page: int, text: str) -> str:
    """Escape the text so it cannot close its own delimiter."""
    return (f'<retrieved_context doc="{html.escape(doc, quote=True)}" page="{int(page)}">\n'
            f"{html.escape(text, quote=False)}\n</retrieved_context>")
