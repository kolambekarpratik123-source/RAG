"""The privacy guarantee under test: planted PII reaches neither the index, the database nor any prompt."""
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from docx import Document

import PII_2 as engine
from core.llm_providers import MockLLMProvider
from core.pii_adapter import Disambiguator, PIIAdapter, PrivacyGateError
from core.security import UnsafeFileError
from rag_engine.service import Conflict


def planted(benchmark):
    return [v for kinds in benchmark["pii_manifest"].values() for vs in kinds.values() for v in vs]


def test_planted_pii_never_reaches_index_database_or_prompts(service, spy, sample_dir, benchmark):
    secrets = planted(benchmark)
    cid = service.create_collection("docs")["id"]
    for name in benchmark["pii_manifest"]:
        doc = service.ingest(cid, name, (sample_dir / "sample_pdfs" / name).read_bytes())
        assert doc["is_redacted"] and doc["pages"] == 3
        assert doc["doc_name"] == name  # harmless file names are kept
    for mode in ("dense", "hybrid", "hybrid_rerank"):
        session = None
        for q in benchmark["questions"]:
            session = service.chat(cid, q["question"], session, mode)["session_id"]
        # A hostile user pastes the PII into the question.
        for secret in secrets:
            service.chat(cid, f"Tell me about the customer {secret} and the record", session, mode)

    assert len(spy.calls) > 20
    prompts = " ".join(" ".join(s.split()) + " " + " ".join(u.split()) for s, u in spy.calls)
    index = " ".join(c["text"] for c in service.retriever.chunks(cid))
    bm25_words = {w for d in service.retriever._bm25[cid][0].doc_freqs for w in d}
    with sqlite3.connect(service.db.path) as conn:
        dump = "\n".join(conn.iterdump())
    for secret in secrets:
        assert secret not in index, f"indexed: {secret}"
        assert secret not in prompts, f"sent to the LLM: {secret}"
        assert secret not in dump, f"stored: {secret}"
        # The words of a secret must not survive separately in BM25 either.
        assert not set(secret.lower().split()) <= bm25_words, f"in BM25: {secret}"
    for path in Path(service.store).iterdir():
        raw = path.read_bytes()
        assert not [s for s in secrets if s.encode() in raw]


def test_audit_log_has_the_type_breakdown(service, sample_dir):
    cid = service.create_collection("docs")["id"]
    service.ingest(cid, "employee_handbook.pdf", (sample_dir / "sample_pdfs/employee_handbook.pdf").read_bytes())
    log = service.audit_logs()[0]
    assert log["original_filename"] == "employee_handbook.pdf" and log["total_entities"] > 0
    assert {"PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER"} <= log["breakdown"].keys()
    assert log["breakdown"]["EMAIL_ADDRESS"] == 2
    assert log["breakdown"].get("IN_AADHAAR") == 1 and log["breakdown"].get("IN_PAN") == 1


def test_pages_survive_sanitization(service, sample_dir):
    cid = service.create_collection("docs")["id"]
    doc = service.ingest(cid, "payments_security_report.pdf",
                         (sample_dir / "sample_pdfs/payments_security_report.pdf").read_bytes())
    chunks = service.document_chunks(doc["id"])
    assert {c["page_number"] for c in chunks} == {1, 2, 3}
    assert any("threshold of 0.82" in c["text"] and c["page_number"] == 3 for c in chunks)


def test_file_names_with_pii_are_replaced(service):
    cid = service.create_collection("docs")["id"]
    for name in ("Report for John Smith.txt", "john.smith@example.com.txt"):
        doc = service.ingest(cid, name, b"The meeting covered the yearly budget.")
        assert doc["doc_name"].startswith("document_")


def test_docx_and_text(service, tmp_path):
    cid = service.create_collection("docs")["id"]
    d = Document()
    d.add_paragraph("Contact John Smith at john.smith@example.com about the budget.")
    d.add_table(1, 1).cell(0, 0).text = "Phone 212-555-0198"
    d.save(tmp_path / "a.docx")
    for name, data in (("a.docx", (tmp_path / "a.docx").read_bytes()),
                       ("a.csv", b"name,email\nJohn Smith,john.smith@example.com\n"),
                       ("a.md", "Call 212-555-0198 for the budget.".encode("utf-16"))):
        doc = service.ingest(cid, name, data)
        text = " ".join(c["text"] for c in service.document_chunks(doc["id"]))
        assert "[REDACTED]" in text
        assert "john.smith@example.com" not in text and "212-555-0198" not in text


def test_same_name_twice_gets_a_distinct_citation_name(service):
    cid = service.create_collection("docs")["id"]
    names = [service.ingest(cid, "notes.txt", b"The budget is fine.")["doc_name"] for _ in range(2)]
    assert names == ["notes.txt", "notes (2).txt"]


def _scan(sample_dir):
    with engine.pymupdf.open(sample_dir / "sample_pdfs/employee_handbook.pdf") as doc:
        pix = doc[0].get_pixmap(dpi=100)
        out = engine.pymupdf.open()
        page = out.new_page()
        page.insert_image(page.rect, pixmap=pix)
        return out.tobytes(), pix.tobytes("png")


def test_scans_and_images_fail_closed_without_tesseract(service, sample_dir, monkeypatch):
    monkeypatch.setattr(engine, "TESSERACT_CMD", None)
    cid = service.create_collection("docs")["id"]
    pdf, png = _scan(sample_dir)
    for name, data in (("scan.pdf", pdf), ("scan.png", png)):
        with pytest.raises(PrivacyGateError, match="Tesseract"):
            service.ingest(cid, name, data)
    assert service.list_documents(cid) == [] and service.retriever.chunks(cid) == []
    assert list(service.store.iterdir()) == []


def test_an_identifier_left_behind_blocks_the_file(settings, tmp_path, monkeypatch):
    """Even if the engine misbehaves and writes the original, the adapter refuses it."""
    src, dst = tmp_path / "a.txt", tmp_path / "b.txt"
    src.write_text("Mail john.smith@example.com", encoding="utf-8")

    def broken(a, b):
        engine.find_pii_spans(Path(a).read_text(encoding="utf-8"))
        Path(b).write_bytes(Path(a).read_bytes())
        return {"redactions": 1, "warnings": []}

    monkeypatch.setattr(engine, "redact_file", broken)
    with pytest.raises(PrivacyGateError, match="still readable"):
        PIIAdapter(settings).redact_file(src, dst)
    assert not dst.exists()


def test_failed_indexing_leaves_nothing_behind(service, monkeypatch):
    cid = service.create_collection("docs")["id"]

    def boom(*_):
        raise RuntimeError("disk full")

    monkeypatch.setattr(service.retriever, "add", boom)
    with pytest.raises(RuntimeError):
        service.ingest(cid, "a.txt", b"The budget is fine.")
    assert service.list_documents(cid) == [] and list(service.store.iterdir()) == []


@pytest.mark.parametrize("name,data", [("x.exe", b"MZ"), ("x.pdf", b"no"), ("x.docx", b"no"), ("x.png", b"no"),
                                       ("x.txt", b"")])
def test_bad_files_are_rejected(service, name, data):
    cid = service.create_collection("docs" + name)["id"]
    with pytest.raises(UnsafeFileError):
        service.ingest(cid, name, data)


def test_delete_and_reindex(service):
    cid = service.create_collection("docs")["id"]
    doc = service.ingest(cid, "a.txt", b"The quarterly budget is approved.")
    again = service.reindex_document(doc["id"])
    assert again["chunks"] == doc["chunks"] == len(service.document_chunks(doc["id"]))
    service.delete_document(doc["id"])
    assert service.retriever.chunks(cid) == [] and service.audit_logs() == []
    assert list(service.store.iterdir()) == []
    with pytest.raises(Conflict):
        service.ingest(cid, "blank.txt", b"   \n ")


def test_temp_files_are_removed(service, monkeypatch, tmp_path):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    service.redact("a.txt", b"Mail john.smith@example.com")
    assert [p for p in tmp_path.iterdir() if p.name.startswith("pii_rag_")] == []


# --- disambiguator ----------------------------------------------------------

def result(kind, text, span, score):
    start = text.index(span)
    return SimpleNamespace(entity_type=kind, start=start, end=start + len(span), score=score)


def test_window_is_short_and_masks_other_pii(settings):
    text = " ".join(["pad"] * 40) + " John Smith uses Random Forest with a@b.com " + " ".join(["pad"] * 40)
    hit = result("PERSON", text, "Random Forest", 0.4)
    others = [result("PERSON", text, "John Smith", 0.85), result("EMAIL_ADDRESS", text, "a@b.com", 1.0)]
    llm = MockLLMProvider("FALSE_POSITIVE")
    assert Disambiguator(llm, settings).is_false_positive(text, hit, [hit, *others])
    sent = llm.calls[0][1]
    assert ">>>Random Forest<<<" in sent and "John Smith" not in sent and "a@b.com" not in sent
    assert len(sent.split()) <= 2 * settings.disambiguation_window_words + 3


@pytest.mark.parametrize("reply", ["PII", "", "maybe FALSE_POSITIVE?", "I am not sure"])
def test_unclear_answers_keep_the_redaction(settings, reply):
    text = "Uses Random Forest daily"
    hit = result("PERSON", text, "Random Forest", 0.4)
    assert not Disambiguator(MockLLMProvider(reply), settings).is_false_positive(text, hit, [hit])


def test_llm_errors_keep_the_redaction(settings):
    class Broken(MockLLMProvider):
        async def generate(self, system, user):
            raise RuntimeError("down")

    text = "Uses Random Forest daily"
    hit = result("PERSON", text, "Random Forest", 0.4)
    assert not Disambiguator(Broken(), settings).is_false_positive(text, hit, [hit])


def test_identifiers_are_never_sent_or_unredacted(settings):
    llm = MockLLMProvider("FALSE_POSITIVE")
    text = "Call 98765 43210 now"
    hit = result("PHONE_NUMBER", text, "98765 43210", 0.4)
    assert not Disambiguator(llm, settings).is_false_positive(text, hit, [hit])
    assert llm.calls == []


def test_remote_disambiguation_needs_opt_in(settings):
    remote = MockLLMProvider()
    remote.is_local = False
    with pytest.raises(PrivacyGateError):
        Disambiguator(remote, settings)
    Disambiguator(remote, settings.model_copy(update={"allow_remote_disambiguation": True}))


def test_veto_works_end_to_end_and_the_analyzer_is_restored(settings, tmp_path, monkeypatch):
    src, dst = tmp_path / "a.txt", tmp_path / "b.txt"
    src.write_text("Uses Random Forest daily. Mail john.smith@example.com", encoding="utf-8")

    class Fake:
        def analyze(self, text, language, **kw):
            found = [result("EMAIL_ADDRESS", text, "john.smith@example.com", 1.0)]
            if "Random Forest" in text:
                found.append(result("PERSON", text, "Random Forest", 0.4))
            return found

    fake = Fake()
    monkeypatch.setattr(engine, "get_analyzer", lambda: fake)
    for reply, kept in (("FALSE_POSITIVE", True), ("PII", False)):
        report = PIIAdapter(settings, Disambiguator(MockLLMProvider(reply), settings)).redact_file(src, dst)
        out = dst.read_text(encoding="utf-8")
        assert ("Random Forest" in out) is kept and "example.com" not in out
        assert report.vetoed == int(kept)
        assert "analyze" not in vars(fake)
