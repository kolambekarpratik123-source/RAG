# Evaluation methodology

A chunk is relevant when it comes from the expected document and page and contains the gold passage verbatim, after
whitespace normalisation. If redaction removed part of the passage, nothing is relevant and recall is 0.

- Precision@K = relevant in top K / K
- Recall@K = relevant in top K / all relevant
- MRR = mean of 1 / rank of the first relevant chunk
- nDCG@K = DCG@K / ideal DCG@K, with DCG = sum of rel / log2(rank + 1)
- RRF(d) = sum over dense and BM25 of 1 / (60 + rank)
- Faithfulness = share of answer sentences supported by a retrieved sentence: token overlap >= 0.6, or overlap >= 0.3
  with embedding cosine >= 0.8. Refusals are excluded.
- Citation validity = valid citations / all citations
- LLM judge: optional 1 to 5 scores, labelled heuristic, reported apart, local models only.

## Privacy versus utility

The same three PDFs are indexed raw and redacted in an in-process index, with the offline mock LLM. Questions are
tagged `none`, `context` (PII sits next to the answer) or `direct` (the answer is PII, so losing it is the goal).
"Non-PII answers" covers `none` and `context`, which is the utility loss that matters.

## Limits

- 3 synthetic documents, 9 pages, 15 questions and one relevant chunk each. P@5 cannot exceed 0.2, and the retrieval
  modes hit a ceiling, so this set cannot rank them.
- The mock LLM is extractive, so faithfulness and citation validity are high by construction. Rerun with a real model
  before drawing conclusions about generation.
- 0 leaks of 25 planted strings is not a recall estimate for real documents. The strings are in formats Presidio knows.
- The refusal threshold (0.45) was set by hand for bge-small, not tuned on held-out data.
