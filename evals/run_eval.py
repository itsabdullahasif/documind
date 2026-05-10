"""Tiny eval harness for DocuMind.

For each question in `questions.json`, we:
  1. Run retrieval over the existing Chroma collection.
  2. Check whether the retrieved chunks contain any expected keyword.
  3. Call generation and check the answer for expected keywords.
  4. Print a per-question pass/fail line and a summary.

This script intentionally uses simple keyword overlap as a smoke-test
signal -- it is not a full evaluation methodology. Add your own
graders for more rigorous evaluation.

Usage:
    python evals/run_eval.py
    python evals/run_eval.py --file evals/questions.json --top-k 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

# Allow running this script directly: `python evals/run_eval.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.generate import answer_question  # noqa: E402
from app.retrieve import retrieve  # noqa: E402


def _hit(text: str, keywords: List[str]) -> bool:
    t = (text or "").lower()
    return any(k.lower() in t for k in keywords)


def run(questions_path: str, top_k: int) -> Dict[str, object]:
    data = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("questions.json must be a JSON array")

    rows: List[Dict[str, object]] = []
    retrieval_hits = 0
    answer_hits = 0

    for entry in data:
        q = entry["question"]
        kws = entry.get("expected_keywords", []) or []

        chunks = retrieve(q, top_k=top_k)
        retrieved_text = "\n".join(str(c.get("text", "")) for c in chunks)
        retrieval_ok = _hit(retrieved_text, kws) if kws else False

        try:
            result = answer_question(q, top_k=top_k)
            answer = str(result.get("answer", ""))
        except Exception as exc:
            answer = f"<generation failed: {exc}>"
        answer_ok = _hit(answer, kws) if kws else False

        if retrieval_ok:
            retrieval_hits += 1
        if answer_ok:
            answer_hits += 1

        rows.append(
            {
                "question": q,
                "retrieval_hit": retrieval_ok,
                "answer_hit": answer_ok,
                "n_chunks": len(chunks),
                "answer_preview": answer[:120],
            }
        )

    n = len(rows)
    summary = {
        "total": n,
        "retrieval_hit_rate": (retrieval_hits / n) if n else 0.0,
        "answer_hit_rate": (answer_hits / n) if n else 0.0,
        "rows": rows,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DocuMind keyword-overlap eval.")
    parser.add_argument(
        "--file",
        default=str(Path(__file__).with_name("questions.json")),
        help="Path to questions JSON file.",
    )
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    summary = run(args.file, top_k=args.top_k)

    print(f"\nDocuMind eval -- {summary['total']} questions\n")
    print(f"{'#':>3}  {'retr':<5}  {'ans':<5}  question")
    print("-" * 70)
    for i, row in enumerate(summary["rows"], start=1):  # type: ignore[arg-type]
        retr = "PASS" if row["retrieval_hit"] else "miss"
        ans = "PASS" if row["answer_hit"] else "miss"
        q = str(row["question"])[:55]
        print(f"{i:>3}  {retr:<5}  {ans:<5}  {q}")

    print()
    print(f"retrieval hit-rate: {summary['retrieval_hit_rate']:.1%}")
    print(f"answer hit-rate:    {summary['answer_hit_rate']:.1%}")
    print()


if __name__ == "__main__":
    main()
