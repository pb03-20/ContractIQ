"""Command line:
    contractiq ingest data/contracts/*.md
    contractiq ask "What are the payment terms?"
    contractiq report <contract_id>
"""
import argparse
import json
import sys
from pathlib import Path

from .service import ContractIQ


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="contractiq")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ingest = sub.add_parser("ingest", help="add contract files (PDF, TXT, MD)")
    p_ingest.add_argument("files", nargs="+", type=Path)
    p_ask = sub.add_parser("ask", help="ask a question across contracts")
    p_ask.add_argument("question")
    p_ask.add_argument("--contract", action="append", dest="contracts")
    sub.add_parser("list", help="list contracts")
    p_report = sub.add_parser("report", help="obligations and rule violations for one contract")
    p_report.add_argument("contract_id")
    args = parser.parse_args(argv)

    svc = ContractIQ(llm=None) if args.cmd != "ask" else ContractIQ()
    if args.cmd == "ingest":
        for path in args.files:
            summary = svc.ingest(path.read_bytes(), path.name)
            print(f"{summary.id}  {summary.name}  ({summary.clauses} clauses, {summary.pages} pages)")
    elif args.cmd == "list":
        for c in svc.contracts():
            print(f"{c.id}  {c.name}  ({c.clauses} clauses)")
    elif args.cmd == "ask":
        answer = svc.ask(args.question, args.contracts)
        print(answer.answer, "\n")
        for c in answer.citations:
            print(f"[{c.ref}] {c.contract_name}, section {c.section} ({c.heading}), page {c.page}: \"{c.quote}\"")
        print(f"\nsupported={answer.supported} latency={answer.latency_ms:.0f} ms")
    elif args.cmd == "report":
        if svc.get_contract(args.contract_id) is None:
            print("Contract not found", file=sys.stderr)
            return 1
        report = {"obligations": [o.model_dump() for o in svc.obligations(args.contract_id)],
                  "violations": [v.model_dump() for v in svc.violations(args.contract_id)]}
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
