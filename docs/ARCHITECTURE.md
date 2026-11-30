# Architecture

`app.py`, `pii_gui.py` and `run_website.bat` are unchanged. `PII_2.py` has two additions: `find_pii_spans` applies
`core/detection_refiner.py`, and the PDF, image and Word redactors call `core/visual_redaction.py`. The RAG system sits beside them.

```mermaid
flowchart LR
  U[Upload] --> V[security: validate]
  V --> G[pii_adapter: PII_2.redact_file]
  G -- fails --> X[Refuse, delete output]
  G --> L{Detected identifier still readable?}
  L -- yes --> X
  L -- no --> C[ingestion: pages, chunks, injection flags]
  C --> DB[(SQLite)]
  C --> VS[(ChromaDB)]
  C --> B[(BM25 in memory)]
  Q[Question] --> QR[redact_query] --> H[Follow-up rewrite] --> R[dense / hybrid / hybrid_rerank]
  VS --> R
  B --> R
  R --> T{Evidence strong enough?}
  T -- no --> RF[Refusal]
  T -- yes --> LLM[LLM: escaped, delimited context] --> CV[Citation verifier] --> A[Answer and badge]
```

```mermaid
erDiagram
  collections ||--o{ documents : holds
  documents ||--o| pii_audit_logs : has
  collections ||--o{ chat_sessions : has
  chat_sessions ||--o{ messages : has
  messages ||--o| feedback : has
  documents {
    text id PK
    text collection_id FK
    text doc_name
    text stored_path
    int is_redacted
  }
  pii_audit_logs {
    text id PK
    text document_id FK
    text original_filename
    int total_entities
    json breakdown
    json warnings
  }
  messages {
    text id PK
    text session_id FK
    text role
    text content
    real retrieval_ms
    real generation_ms
  }
```

## Design notes

- **Adapter.** `PII_2.py` returns only a count, so the adapter wraps `analyze` on the engine's analyzer instance, under
  a lock, while a file is processed. It records entity types and then removes the wrapper.
- **Refiner.** Used by `PII_2.find_pii_spans` and, while a file is processed, by that wrapper instead. `core/detection_refiner.py` adds capitalised names, Indian addresses and UPI IDs, and
  drops durations tagged as dates (ages are kept as PII) and IN_PAN hits with no digit.
- **Fail closed.** Any engine error deletes the output. Afterwards the adapter checks that no email, phone, card or ID
  it detected is still in the output text. It cannot catch what Presidio never detected.
- **Originals are not stored.** Only the sanitized copy is kept, in `data/runtime/documents`. The audit log keeps the
  original file name, locally.
- **Unsanitized documents** (`sanitize=false`, API only) can be used with local models. A remote LLM is refused.
- **File names** in which PII is detected are replaced, because they appear in prompts as citations.
- **Disambiguator** (off by default). It sends about 15 words each side of a hit scored 0.25 to 0.55, with other
  detections masked. Only an exact `FALSE_POSITIVE` un-redacts; spans with `@` or 5+ digits are never sent. Remote
  models need `ALLOW_REMOTE_DISAMBIGUATION=true`. Presidio normally gives spaCy names and dates a fixed 0.85, so most
  name and date false positives are outside this band.
- **Prompt injection.** Flagged chunks are withheld from the model. The scan is pattern-based and can be evaded; the
  escaped `<retrieved_context>` block and the system prompt are the second layer.
