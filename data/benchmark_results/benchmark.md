Embedding backend: bge. Generator: offline mock.

| Corpus | Mode | P@5 | R@5 | MRR | nDCG@5 | R@5 (non-PII answers) | Faithfulness | Citation validity | Refusals (non-PII) | Refusals (PII answers) | PII answered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unredacted | dense | 0.200 | 1.000 | 0.950 | 0.962 | 1.000 | 1.000 | 1.000 | 0.083 | 0.000 | 0.333 |
| unredacted | hybrid | 0.200 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.083 | 0.000 | 0.333 |
| unredacted | hybrid_rerank | 0.200 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.083 | 0.000 | 0.333 |
| redacted | dense | 0.160 | 0.800 | 0.800 | 0.800 | 1.000 | 1.000 | 1.000 | 0.083 | 0.000 | 0.000 |
| redacted | hybrid | 0.160 | 0.800 | 0.747 | 0.759 | 1.000 | 1.000 | 1.000 | 0.083 | 0.000 | 0.000 |
| redacted | hybrid_rerank | 0.160 | 0.800 | 0.800 | 0.800 | 1.000 | 1.000 | 1.000 | 0.083 | 0.000 | 0.000 |

Planted PII strings found in the index: unredacted 25/25, redacted 0/25. Entities detected and protected: 29.

| Mode | Δ Recall | Δ nDCG | Δ Faithfulness | Δ Recall (non-PII answers) |
|---|---|---|---|---|
| dense | -0.200 | -0.162 | +0.000 | +0.000 |
| hybrid | -0.200 | -0.241 | +0.000 | +0.000 |
| hybrid_rerank | -0.200 | -0.200 | +0.000 | +0.000 |
