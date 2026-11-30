"""Detection fixes: what is now caught, what is now kept, and what must not change."""
import pytest

import PII_2 as engine
from core.detection_refiner import is_duration
from core.pii_adapter import PIIAdapter


@pytest.fixture
def redact(settings, tmp_path):
    def run(text, **over):
        src, dst = tmp_path / "a.txt", tmp_path / "b.txt"
        src.write_text(text, encoding="utf-8")
        PIIAdapter(settings.model_copy(update=over)).redact_file(src, dst)
        return dst.read_text(encoding="utf-8")

    return run


@pytest.mark.parametrize("text,secret", [
    ("The form was signed by SUNITA KULKARNI on site.", "KULKARNI"),
    ("Patient: ARVIND DESHMUKH was discharged.", "DESHMUKH"),
    ("Name: MEERA IYER", "IYER"),
    ("Pay to rohan.k@ybl before noon.", "rohan.k@ybl"),
    ("UPI: 9823012345@paytm", "9823012345@paytm"),
    ("Send it to House No. 12, Gandhi Nagar, Nashik 422001.", "Gandhi Nagar"),
    ("Lives at Plot 7/B, Shivaji Road, Kothrud, Pune - 411038", "Shivaji Road"),
    ("Address: 221 Linking Road, Bandra West, Mumbai 400050", "Linking Road"),
    ("PIN code: 560034", "560034"),
])
def test_missed_pii_is_now_caught(redact, text, secret):
    assert secret not in redact(text)


@pytest.mark.parametrize("text", [
    "Backups run every 45 minutes.", "Keep logs for 18 months.", "Retention is at least five years.",
    "Reply within 3 business days.", "Testing takes 6 to 8 weeks."])
def test_durations_are_kept(redact, text):
    assert redact(text) == text


@pytest.mark.parametrize("text,secret", [
    ("Born on 4 March 1990.", "1990"), ("The visit was on 12/03/2021.", "12/03/2021"),
    ("Email sunita.k@example.com please.", "sunita.k@example.com"), ("PAN ABCPS1234K", "ABCPS1234K")])
def test_real_pii_is_still_removed(redact, text, secret):
    assert secret not in redact(text)


@pytest.mark.parametrize("text", ["glomerular filtration", "The algorithms were successful and consistent."])
def test_ordinary_ten_letter_words_are_not_pans(redact, text):
    assert redact(text) == text


@pytest.mark.parametrize("text", [
    "The flat rate, the plot and the house style are unchanged.", "Block 3, phase 2 of the test, passed.",
    "Follow us @handle today.", "The HTTP API and JSON schema are stable."])
def test_lookalikes_are_not_addresses_or_upi(settings, text):
    assert PIIAdapter(settings).redact_query(text) == (text, 0)


@pytest.mark.parametrize("text,span", [("She is 45 years old", "45 years"), ("aged 45 years", "45 years"),
                                       ("age: 45 years", "45 years"), ("in March 1990", "March 1990")])
def test_ages_and_dates_are_not_durations(text, span):
    start = text.index(span)
    assert not is_duration(text, start, start + len(span))


def test_questions_are_covered_too(settings):
    out, n = PIIAdapter(settings).redact_query("Did SUNITA KULKARNI pay rohan.k@ybl?")
    assert "KULKARNI" not in out and "rohan.k" not in out and n >= 2


def test_can_be_switched_off(redact):
    assert "rohan.k@ybl" in redact("Pay to rohan.k@ybl", refine_detection=False)
    assert "analyze" not in vars(engine.get_analyzer())


def test_address_and_name_in_a_pdf_that_wraps(settings, tmp_path):
    src, dst = tmp_path / "a.pdf", tmp_path / "b.pdf"
    with engine.pymupdf.open() as doc:
        page = doc.new_page()
        for y, line in ((72, "Signed by SUNITA KULKARNI. Send it to House No. 12, Gandhi"),
                        (86, "Nagar, Nashik 422001. Backups run every 45 minutes."), (120, "UPI rohan.k@ybl")):
            page.insert_text((72, y), line)
        doc.save(src)
    PIIAdapter(settings).redact_file(src, dst)
    with engine.pymupdf.open(dst) as doc:
        text = " ".join(doc[0].get_text().split())
    for secret in ("KULKARNI", "Gandhi", "Nagar", "422001", "rohan.k"):
        assert secret not in text
    assert "every 45 minutes" in text


@pytest.mark.parametrize("text,secret", [
    ("Guardian - TARUN BOSE", "BOSE"),
    ("Ship to Village Rampur, Post Sadar, Dist. Meerut 250001", "Rampur"),
    ("Signed by SUNITA KULKARNI. Pay rohan.k@ybl", "rohan.k"),
])
def test_the_engine_itself_is_fixed(text, secret):
    """The website, desktop app and command line call the engine without the adapter."""
    assert secret not in engine.redact_string(text)[0]


@pytest.mark.parametrize("text", ["Data older than 13 months is purged.", "Over the last decade costs fell."])
def test_the_engine_keeps_durations(text):
    assert engine.redact_string(text) == (text, 0)


def test_engine_switch(monkeypatch):
    monkeypatch.setattr(engine, "REFINE", False)
    assert "rohan.k" in engine.redact_string("Pay rohan.k@ybl")[0]


def test_the_adapter_restores_the_engine_setting(redact):
    before = engine.REFINE
    redact("Pay rohan.k@ybl")
    assert engine.REFINE is before


def test_command_line(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    src = tmp_path / "in.txt"
    src.write_text("Signed by SUNITA KULKARNI, pay rohan.k@ybl. Backups run every 45 minutes.", encoding="utf-8")
    script = Path(engine.__file__)
    subprocess.run([sys.executable, str(script), str(src)], cwd=tmp_path, check=True, capture_output=True)
    out = (tmp_path / "in_redacted.txt").read_text(encoding="utf-8")
    assert "KULKARNI" not in out and "rohan.k" not in out and "every 45 minutes" in out


def test_website():
    import io

    import app as webapp

    client = webapp.app.test_client()
    body = b"Signed by SUNITA KULKARNI, pay rohan.k@ybl. Backups run every 45 minutes."
    job = client.post("/api/redact", data={"file": (io.BytesIO(body), "n.txt")},
                      content_type="multipart/form-data").json["job"]
    out = client.get(f"/api/text/{job}/redacted").json["text"]
    client.post(f"/api/delete/{job}")
    assert "KULKARNI" not in out and "rohan.k" not in out and "every 45 minutes" in out


def test_desktop_app_uses_the_same_engine():
    import ast
    from pathlib import Path

    tree = ast.parse((Path(engine.__file__).parent / "pii_gui.py").read_text(encoding="utf-8"))
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert "PII_2" in imported
