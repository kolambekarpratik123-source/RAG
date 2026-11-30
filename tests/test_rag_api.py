import base64

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app


@pytest.fixture
def api(service):
    return TestClient(create_app(service), raise_server_exceptions=False)


@pytest.fixture
def cid(api):
    return api.post("/api/collections", json={"name": "docs"}).json()["id"]


def upload(api, cid, name="notes.txt", data=b"Certificates are rotated by automated tooling. Contact john.smith@example.com."):
    return api.post("/api/documents", files={"file": (name, data)}, data={"collection_id": cid})


def test_health(api):
    body = api.get("/health").json()
    assert body["status"] == "ok" and "ocr_available" in body


def test_redact(api):
    r = api.post("/api/redact", files={"file": ("a.txt", b"Mail john.smith@example.com")})
    assert r.status_code == 200 and r.json()["filename"] == "a_redacted.txt"
    assert b"john.smith" not in base64.b64decode(r.json()["content_base64"])
    assert r.json()["report"]["entities"]["EMAIL_ADDRESS"] == 1


def test_full_flow(api, cid):
    doc = upload(api, cid)
    assert doc.status_code == 201 and doc.json()["is_redacted"]
    doc_id = doc.json()["id"]
    assert [d["id"] for d in api.get(f"/api/collections/{cid}/documents").json()] == [doc_id]
    assert "john.smith" not in api.get(f"/api/documents/{doc_id}/chunks").text

    chat = api.post("/api/chat", json={"collection_id": cid, "question": "How are certificates rotated?"})
    assert chat.status_code == 200, chat.text
    body = chat.json()
    assert "automated tooling" in body["answer"] and body["badge"] == "Citations Verified"
    assert body["valid_citations"] == [["notes.txt", 1]] and body["sources"][0]["rerank_score"] is not None

    more = api.post("/api/chat", json={"collection_id": cid, "question": "How are they rotated?",
                                       "session_id": body["session_id"], "mode": "dense"}).json()
    assert more["session_id"] == body["session_id"] and "certificates" in more["question_used"]
    assert len(api.get(f"/api/chat/{body['session_id']}/messages").json()) == 4

    for rating in (1, -1):
        assert api.post("/api/feedback", json={"message_id": body["message_id"], "rating": rating}).status_code == 200
    stats = api.get("/api/analytics").json()
    assert stats["documents"] == 1 and stats["entities_by_type"]["EMAIL_ADDRESS"] == 1
    assert len(stats["answers"]) == 2 and (stats["thumbs_up"], stats["thumbs_down"]) == (0, 1)
    assert api.get("/api/audit").json()[0]["redacted_filename"] == "notes.txt"

    assert api.post(f"/api/documents/{doc_id}/reindex").json()["chunks"] == 1
    assert api.delete(f"/api/documents/{doc_id}").status_code == 200
    after = api.post("/api/chat", json={"collection_id": cid, "question": "How are certificates rotated?"})
    assert after.json()["refused"]
    assert api.delete(f"/api/collections/{cid}").status_code == 200
    assert api.get("/api/collections").json() == []


def test_errors(api, cid):
    assert upload(api, cid, "x.exe", b"MZ").status_code == 400
    assert upload(api, cid, "x.pdf", b"%PDF broken").status_code == 422
    assert upload(api, "missing").status_code == 404
    assert api.post("/api/collections", json={"name": "docs"}).status_code == 409
    assert api.post("/api/collections", json={"name": ""}).status_code == 422
    assert api.delete("/api/documents/nope").status_code == 404
    assert api.get("/api/chat/nope/messages").status_code == 404
    assert api.post("/api/feedback", json={"message_id": "nope", "rating": 1}).status_code == 404
    bad = {"collection_id": cid, "question": "x"}
    assert api.post("/api/chat", json={**bad, "mode": "magic"}).status_code == 422
    assert api.post("/api/chat", json={**bad, "top_k": 0}).status_code == 422
    assert api.post("/api/chat", json={**bad, "session_id": "nope"}).status_code == 404


def test_a_session_cannot_be_used_from_another_collection(api, cid):
    upload(api, cid)
    sid = api.post("/api/chat", json={"collection_id": cid, "question": "certificates?"}).json()["session_id"]
    other = api.post("/api/collections", json={"name": "other"}).json()["id"]
    r = api.post("/api/chat", json={"collection_id": other, "question": "certificates?", "session_id": sid})
    assert r.status_code == 404


def test_upload_limit(api, cid, service):
    service.settings = service.settings.model_copy(update={"max_upload_mb": 1})
    assert upload(api, cid, data=b"x" * (1024 * 1024 + 1)).status_code == 400


def test_unexpected_errors_do_not_leak_details(api, cid, service, monkeypatch):
    def boom(*_, **__):
        raise RuntimeError("secret john.smith@example.com")

    monkeypatch.setattr(service, "chat", boom)
    r = api.post("/api/chat", json={"collection_id": cid, "question": "x"})
    assert r.status_code == 500 and "secret" not in r.text


def test_remote_llm_is_blocked_for_unsanitized_documents(api, cid, service, spy):
    api.post("/api/documents", files={"file": ("raw.txt", b"Certificates are rotated by automated tooling.")},
             data={"collection_id": cid, "sanitize": "false"})
    spy.is_local = False
    r = api.post("/api/chat", json={"collection_id": cid, "question": "How are certificates rotated?"})
    assert r.status_code == 403 and spy.calls == []


def test_benchmark(api, sample_dir, monkeypatch):
    from rag_engine import evaluator

    monkeypatch.setattr(evaluator.run_benchmark, "__defaults__",
                        (5, None, sample_dir / "rag_eval_benchmark.json"))
    r = api.post("/api/benchmark", json={"k": 3})
    assert r.status_code == 200, r.text
    assert r.json()["k"] == 3 and set(r.json()["arms"]) == {"redacted", "unredacted"}
