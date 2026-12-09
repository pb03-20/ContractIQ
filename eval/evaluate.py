"""Evaluate retrieval and answers on a labelled question set.

    python -m eval.evaluate                       # sample set, models from env/config
    python -m eval.evaluate --questions my.jsonl --contracts path/to/contracts

Question format (JSONL), one per line:
    {"question": ..., "contract": "<file name>", "relevant_sections": ["3.2"], "answer_contains": ["90 days"]}
    {"question": ..., "answerable": false}       # the system should abstain

Reports Recall@5 and MRR@10 (retrieval after reranking), answer accuracy, abstention accuracy,
rate of answers whose sentences the checker had to drop, and latency p50/p95.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from contractiq.config import get_settings
from contractiq.service import ContractIQ

ROOT = Path(__file__).resolve().parents[1]


def ranked_sections(svc: ContractIQ, question: str, contract_id: str | None) -> list[str]:
    s = svc.settings
    pool = svc.index.search(question, s.bm25_k, s.dense_k, [contract_id] if contract_id else None)[:40]
    scores = svc.reranker.score(question, [c.text for c in pool])
    ordered = [c for _, c in sorted(zip(scores, pool), key=lambda x: -x[0])]
    return [svc._clauses[c.clause_id].section for c in ordered]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions.jsonl")
    parser.add_argument("--contracts", type=Path, default=ROOT / "data" / "contracts")
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "eval_report.json")
    args = parser.parse_args()

    settings = get_settings()
    work = Path(tempfile.mkdtemp(prefix="contractiq-eval-", dir=ROOT / "output"))
    settings.database_url, settings.index_dir = f"sqlite:///{work}/eval.db", work / "index"
    svc = ContractIQ(settings)
    ids = {p.name: svc.ingest(p.read_bytes(), p.name).id for p in sorted(args.contracts.iterdir())
           if p.suffix.lower() in {".pdf", ".txt", ".md"}}

    rows, recall5, rr10, latencies = [], [], [], []
    for line in args.questions.read_text().splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        answerable = q.get("answerable", True)
        contract_id = ids.get(q.get("contract")) if answerable else None
        row = {"question": q["question"], "answerable": answerable}
        if answerable:
            sections = ranked_sections(svc, q["question"], contract_id)
            relevant = set(q["relevant_sections"])
            hit = next((i for i, sec in enumerate(sections[:10], start=1) if sec in relevant), None)
            recall5.append(float(hit is not None and hit <= 5))
            rr10.append(1.0 / hit if hit else 0.0)
            row["first_relevant_rank"] = hit

        started = time.perf_counter()
        answer = svc.ask(q["question"], [contract_id] if contract_id else None)
        latencies.append((time.perf_counter() - started) * 1000)
        text = answer.answer.lower()
        if answerable:
            row["correct"] = (not answer.abstained) and all(a.lower() in text for a in q["answer_contains"])
        else:
            row["correct"] = answer.abstained
        row.update(answer=answer.answer, abstained=answer.abstained, removed=answer.removed_sentences,
                   latency_ms=round(latencies[-1], 1))
        rows.append(row)
        print(f"{'OK ' if row['correct'] else 'BAD'} {latencies[-1]:6.0f} ms  {q['question']}  ->  {answer.answer[:90]}")

    answerable_rows = [r for r in rows if r["answerable"]]
    summary = {
        "questions": len(rows),
        "recall@5": round(float(np.mean(recall5)), 3) if recall5 else None,
        "mrr@10": round(float(np.mean(rr10)), 3) if rr10 else None,
        "answer_accuracy": round(float(np.mean([r["correct"] for r in answerable_rows])), 3) if answerable_rows else None,
        "abstention_accuracy": round(float(np.mean([r["correct"] for r in rows if not r["answerable"]])), 3)
        if any(not r["answerable"] for r in rows) else None,
        "answers_with_removed_sentences": sum(bool(r["removed"]) for r in rows),
        "latency_ms_p50": round(float(np.percentile(latencies, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(latencies, 95)), 1),
        "models": svc.model_info,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Full report: {args.out}")


if __name__ == "__main__":
    main()
