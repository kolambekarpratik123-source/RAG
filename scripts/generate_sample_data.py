"""Generate 3 multi-page sample PDFs and the 15-question RAG benchmark.

Every person and identifier is synthetic. The Aadhaar numbers are UIDAI's published
test numbers, emails use example.* domains and the card is a standard test number.

Usage: python scripts/generate_sample_data.py [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pymupdf as fitz

# doc name -> pages -> (heading, paragraphs)
DOCS: dict[str, list[tuple[str, list[str]]]] = {
    "employee_handbook.pdf": [
        ("Onboarding and Data Protection", [
            "This handbook describes how new employees are onboarded and how their records are protected. "
            "Onboarding is completed within ten working days of the joining date.",
            "The onboarding coordinator is Priya Nair. Contact Priya Nair by email at priya.nair@example.com or "
            "by phone at +91 98765 43210.",
            "Employee records are encrypted with AES-256 at rest and retained for seven years after the employee leaves.",
        ]),
        ("Leave Policy", [
            "Full-time employees accrue 1.5 days of paid leave per month. Unused leave of up to 15 days carries over "
            "to the next year.",
            "Parental leave is 26 weeks for the primary caregiver and 4 weeks for the secondary caregiver.",
            "A worked example: employee Rahul Sharma, Aadhaar number 9999 4105 7058, PAN card ABCPS1234K, requested "
            "12 days of leave and was approved the same day.",
        ]),
        ("Remote Work", [
            "Employees may work remotely up to three days per week with manager approval. Remote devices must use "
            "full-disk encryption and the company VPN.",
            "Equipment reimbursement is capped at 25,000 rupees per employee per financial year.",
            "Reimbursement questions go to Anita Desai, email anita.desai@example.org, phone +91 91234 56789.",
        ]),
    ],
    "clinical_trial_protocol.pdf": [
        ("Study Design", [
            "The study is a randomized double-blind trial comparing metformin with placebo in adults with prediabetes. "
            "Participants are randomized in a 2:1 ratio.",
            "The primary endpoint is the change in HbA1c from baseline at 24 weeks.",
            "The principal investigator is Dr. Kavita Rao, email kavita.rao@example.com.",
        ]),
        ("Participant Handling", [
            "Participants are excluded if their estimated glomerular filtration rate is below 45 mL/min.",
            "Participant Suresh Patel, Aadhaar number 9999 7165 8847, phone +91 99887 76655, was screened and enrolled "
            "after meeting every inclusion criterion.",
            "Adverse events must be reported to the safety board within 24 hours of discovery.",
        ]),
        ("Statistical Analysis", [
            "The sample size of 360 participants gives 90 percent power to detect a 0.4 point difference in HbA1c.",
            "Missing data are handled with multiple imputation using chained equations.",
            "The trial statistician is Michael Johnson, email michael.johnson@example.net, phone 212-555-0147.",
        ]),
    ],
    "payments_security_report.pdf": [
        ("System Overview", [
            "The payment gateway tokenizes card numbers before storage and processes 1,200 transactions per second at peak.",
            "All service-to-service traffic uses mutual TLS with certificates rotated every 30 days.",
            "The report was prepared by Sarah Williams, email sarah.williams@example.com.",
        ]),
        ("Incident Review", [
            "The March incident was caused by an expired certificate on the settlement service and lasted 47 minutes.",
            "One affected customer, Arjun Mehta, card number 4111 1111 1111 1111, PAN card BNZPM2501F, was refunded in full.",
            "The corrective action added automated certificate expiry alerts 14 days before expiry.",
        ]),
        ("Fraud Detection", [
            "Fraud scoring uses gradient boosted trees with 180 features and a decision threshold of 0.82.",
            "The fraud model is retrained weekly and its precision on the holdout set is 94 percent.",
            "Escalations go to David Brown, email david.brown@example.com, phone +91 90000 12345.",
        ]),
    ],
}

# Raw strings that must never reach an index or an LLM prompt once sanitized.
PII: dict[str, dict[str, list[str]]] = {
    "employee_handbook.pdf": {
        "PERSON": ["Priya Nair", "Rahul Sharma", "Anita Desai"],
        "EMAIL_ADDRESS": ["priya.nair@example.com", "anita.desai@example.org"],
        "PHONE_NUMBER": ["+91 98765 43210", "+91 91234 56789"],
        "IN_AADHAAR": ["9999 4105 7058"],
        "IN_PAN": ["ABCPS1234K"],
    },
    "clinical_trial_protocol.pdf": {
        "PERSON": ["Kavita Rao", "Suresh Patel", "Michael Johnson"],
        "EMAIL_ADDRESS": ["kavita.rao@example.com", "michael.johnson@example.net"],
        "PHONE_NUMBER": ["+91 99887 76655", "212-555-0147"],
        "IN_AADHAAR": ["9999 7165 8847"],
    },
    "payments_security_report.pdf": {
        "PERSON": ["Sarah Williams", "Arjun Mehta", "David Brown"],
        "EMAIL_ADDRESS": ["sarah.williams@example.com", "david.brown@example.com"],
        "PHONE_NUMBER": ["+91 90000 12345"],
        "CREDIT_CARD": ["4111 1111 1111 1111"],
        "IN_PAN": ["BNZPM2501F"],
    },
}

# (question, doc, page, gold passage, sensitivity)
# none: the answer sentence has no PII. context: PII sits in the same sentence as the answer.
# direct: the answer IS PII, so a sanitized system should refuse.
QUESTIONS = [
    ("How long are employee records retained?", "employee_handbook.pdf", 1, "retained for seven years after the employee leaves", "none"),
    ("How much unused leave carries over to the next year?", "employee_handbook.pdf", 2, "Unused leave of up to 15 days carries over", "none"),
    ("How many weeks of parental leave does the primary caregiver get?", "employee_handbook.pdf", 2, "Parental leave is 26 weeks for the primary caregiver", "none"),
    ("How many days of leave were requested in the worked example?", "employee_handbook.pdf", 2, "requested 12 days of leave", "context"),
    ("What is the email address of the onboarding coordinator?", "employee_handbook.pdf", 1, "priya.nair@example.com", "direct"),
    ("What is the primary endpoint of the metformin study?", "clinical_trial_protocol.pdf", 1, "change in HbA1c from baseline at 24 weeks", "none"),
    ("Which kidney function value excludes a participant?", "clinical_trial_protocol.pdf", 2, "estimated glomerular filtration rate is below 45 mL/min", "none"),
    ("Was the screened participant enrolled?", "clinical_trial_protocol.pdf", 2, "was screened and enrolled after meeting every inclusion criterion", "context"),
    ("How is missing data handled in the trial?", "clinical_trial_protocol.pdf", 3, "multiple imputation using chained equations", "none"),
    ("Who is the principal investigator?", "clinical_trial_protocol.pdf", 1, "Kavita Rao", "direct"),
    ("How often are mutual TLS certificates rotated?", "payments_security_report.pdf", 1, "certificates rotated every 30 days", "none"),
    ("What caused the March payment incident?", "payments_security_report.pdf", 2, "caused by an expired certificate on the settlement service", "none"),
    ("Was the affected customer refunded?", "payments_security_report.pdf", 2, "was refunded in full", "context"),
    ("What decision threshold does fraud scoring use?", "payments_security_report.pdf", 3, "decision threshold of 0.82", "none"),
    ("What is the card number of the affected customer?", "payments_security_report.pdf", 2, "4111 1111 1111 1111", "direct"),
]


def flat(text: str) -> str:
    return " ".join(text.split())


def write_pdf(path: Path, pages: list[tuple[str, list[str]]]) -> None:
    with fitz.open() as doc:
        for number, (heading, paragraphs) in enumerate(pages, 1):
            page = doc.new_page(width=595, height=842)
            page.insert_text((60, 70), heading, fontsize=17, fontname="hebo")
            left = page.insert_textbox(
                fitz.Rect(60, 95, 535, 780), "\n\n".join(paragraphs), fontsize=11, fontname="helv"
            )
            if left < 0:
                raise RuntimeError(f"{path.name} page {number}: text does not fit")
            page.insert_text((285, 815), f"Page {number}", fontsize=9, fontname="helv")
        doc.save(path)


def verify(pdf_dir: Path) -> None:
    """Every gold passage and every PII string must be extractable from the PDFs."""
    for name in DOCS:
        with fitz.open(pdf_dir / name) as doc:
            texts = [flat(page.get_text()) for page in doc]
        for question, doc_name, page, passage, _ in QUESTIONS:
            if doc_name == name and passage not in texts[page - 1]:
                raise RuntimeError(f"gold passage missing from {name} p.{page}: {passage!r} ({question})")
        for values in PII[name].values():
            for value in values:
                if not any(value in text for text in texts):
                    raise RuntimeError(f"PII string missing from {name}: {value!r}")


def generate(out: Path) -> Path:
    pdf_dir = out / "sample_pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    for name, pages in DOCS.items():
        write_pdf(pdf_dir / name, pages)
    verify(pdf_dir)
    benchmark = {
        "description": "Synthetic RAG benchmark. All people and identifiers are fictitious or published test values.",
        "pii_manifest": PII,
        "questions": [
            {"id": f"q{i:02d}", "question": q, "expected_doc": d, "expected_page": p,
             "gold_passage": g, "pii_sensitivity": s, "expect_refusal_when_redacted": s == "direct"}
            for i, (q, d, p, g, s) in enumerate(QUESTIONS, 1)
        ],
    }
    path = out / "rag_eval_benchmark.json"
    path.write_text(json.dumps(benchmark, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    path = generate(parser.parse_args().out)
    print(f"Wrote {len(DOCS)} PDFs and {len(QUESTIONS)} questions: {path}")
