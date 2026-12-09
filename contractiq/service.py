"""ContractIQ service: ingestion, question answering, obligations and rule checks."""
import re
import threading
import time
import uuid
from pathlib import Path

from .agents.graph import REF, best_sentence, build_graph, split_sentences
from .agents.llm import load_llm
from .analysis.obligations import extract_obligations
from .analysis.rules import check_rules, load_rules
from .config import Settings, get_settings
from .ingest import chunk, parse
from .retrieval import HybridIndex, load_embedder, load_reranker
from .schemas import Answer, Citation, ContractSummary, Obligation, Violation
from .store.db import Clause, Contract, Store


ACRONYMS = {"nda", "msa", "sla", "sow", "dpa", "po", "llp", "ltd"}


def index_text(clause: Clause, contract_name: str) -> str:
    """What gets embedded/BM25-indexed/reranked: the clause plus contract name and section title, so
    questions like "the liability cap in the NDA" can match a clause that never says "NDA"."""
    return f"{contract_name} - {clause.heading}. {clause.text}"


def contract_name_from(filename: str) -> str:
    words = re.split(r"[_\-\s]+", Path(filename).stem)
    return " ".join(w.upper() if w.lower() in ACRONYMS else w.capitalize() for w in words if w)


def _limit_threads(n: int) -> None:
    """On a busy shared CPU, fewer torch threads is much faster than one per core."""
    if n > 0:
        try:
            import torch

            torch.set_num_threads(n)
        except ImportError:
            pass


class ContractIQ:
    def __init__(self, settings: Settings | None = None, embedder=None, reranker=None, llm="auto"):
        self.settings = s = settings or get_settings()
        _limit_threads(s.torch_threads)
        self.store = Store(s.database_url)
        self._clauses = {c.id: c for c in self.store.clauses()}
        self._names = {c.id: c.name for c in self.store.list_contracts()}
        self.index = HybridIndex(embedder or load_embedder(s.embedder, s.embed_model), s.index_dir)
        if not self.index.load():
            clauses = list(self._clauses.values())
            self.index.add([c.id for c in clauses], [index_text(c, self._names[c.contract_id]) for c in clauses],
                           [c.contract_id for c in clauses])
        self.reranker = reranker or load_reranker(s.reranker, s.reranker_model)
        self.llm = load_llm(s.llm_backend, s.llm_model, s.llm_max_new_tokens) if llm == "auto" else llm
        self.rules = load_rules(s.rules_path)
        self._write_lock = threading.Lock()  # the index is rebuilt on ingest
        self.graph = build_graph(self.index, self.reranker, self.llm, s, self._label)

    @property
    def model_info(self) -> dict[str, str]:
        return {"embedder": self.index.embedder.name, "reranker": self.reranker.name,
                "llm": self.llm.name if self.llm else "extractive"}

    def _label(self, clause_id: str) -> str:
        c = self._clauses[clause_id]
        return f"{self._names.get(c.contract_id, '?')}, section {c.section} {c.heading}, page {c.page}"

    # ---------- contracts ----------
    def ingest(self, data: bytes, filename: str, name: str | None = None) -> ContractSummary:
        doc = parse(data, filename)
        chunks = chunk(doc, self.settings.chunk_max_chars)
        contract = Contract(id=str(uuid.uuid4()), name=name or contract_name_from(filename),
                            filename=filename,
                            pages=len(doc.page_starts), text=doc.text)
        contract.clauses = [
            Clause(id=f"{contract.id}:{c.idx}", idx=c.idx, section=c.section, heading=c.heading, text=c.text,
                   page=c.page, start=c.start, end=c.end)
            for c in chunks
        ]
        with self._write_lock:
            self.store.add_contract(contract)
            clauses = self.store.clauses(contract.id)
            self.index.add([c.id for c in clauses], [index_text(c, contract.name) for c in clauses],
                           [contract.id] * len(clauses))
            self._clauses.update({c.id: c for c in clauses})
            self._names[contract.id] = contract.name
        return self._summary(contract, len(clauses))

    def _summary(self, contract: Contract, clauses: int | None = None) -> ContractSummary:
        return ContractSummary(id=contract.id, name=contract.name, filename=contract.filename, pages=contract.pages,
                               clauses=clauses if clauses is not None else self.store.clause_count(contract.id),
                               created_at=contract.created_at)

    def contracts(self) -> list[ContractSummary]:
        return [self._summary(c) for c in self.store.list_contracts()]

    def get_contract(self, contract_id: str) -> Contract | None:
        return self.store.get_contract(contract_id)

    # ---------- analysis ----------
    def obligations(self, contract_id: str) -> list[Obligation]:
        return [o for c in self.store.clauses(contract_id) for o in extract_obligations(c)]

    def violations(self, contract_id: str) -> list[Violation]:
        return check_rules(contract_id, self.store.clauses(contract_id), self.rules)

    # ---------- Q&A ----------
    def ask(self, question: str, contract_ids: list[str] | None = None) -> Answer:
        started = time.perf_counter()
        state = self.graph.invoke({"question": question, "contract_ids": contract_ids, "attempt": 1, "trace": []})
        citations = []
        evidence = state.get("evidence") or []
        used = sorted({int(n) for n in REF.findall(state["answer"])})
        sentences = split_sentences(state["answer"])
        for n in used:
            if not 1 <= n <= len(evidence):
                continue
            clause = self._clauses[evidence[n - 1].clause_id]
            claim = " ".join(REF.sub("", x) for x in sentences if f"[{n}]" in x) or question
            citations.append(Citation(
                ref=n, clause_id=clause.id, contract_id=clause.contract_id,
                contract_name=self._names.get(clause.contract_id, ""), section=clause.section,
                heading=clause.heading, page=clause.page, quote=best_sentence(clause.text, claim)[:500],
            ))
        return Answer(
            question=question, answer=state["answer"], supported=state.get("supported", False),
            abstained=state.get("abstained", False), citations=citations, removed_sentences=state.get("removed", []),
            trace=state["trace"], latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )
