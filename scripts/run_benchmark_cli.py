"""Run the retrieval and privacy-vs-utility benchmark and save Markdown, CSV and JSON reports.

Usage: python scripts/run_benchmark_cli.py [--k 5] [--out data/benchmark_results]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import get_settings  # noqa: E402
from rag_engine.evaluator import run_benchmark, table_rows, to_markdown  # noqa: E402
from rag_engine.retriever import make_models  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "benchmark_results")
    args = parser.parse_args()
    settings = get_settings()
    result = run_benchmark(settings, *make_models(settings), k=args.k)
    args.out.mkdir(parents=True, exist_ok=True)
    md = f"Embedding backend: {settings.embedding_backend}. Generator: offline mock.\n\n{to_markdown(result)}\n"
    (args.out / "benchmark.md").write_text(md, encoding="utf-8")
    (args.out / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    rows = table_rows(result)
    with open(args.out / "benchmark.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sys.stdout.reconfigure(encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
