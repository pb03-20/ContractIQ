"""Agentic RAG workflow (LangGraph).

    retrieve -> verify_clauses --(evidence)--> generate -> check_answer -> END
                     |                                        |
                     +--(none, retries left)--> rewrite_query -+-> retrieve
                     +--(none, no retries)----> abstain -> END

- Retriever: hybrid BM25 + dense search, cross-encoder rerank.
- Clause verifier: keeps only clauses the reranker scores as relevant.
- Answer writer: LLM (or extractive) answer citing clauses as [n].
- Answer checker: drops any sentence without a citation, or whose cited
  clause does not support it; abstains if nothing survives.
"""
import re
import time
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from ..retrieval import Candidate, LexicalReranker, tokenize

NOT_FOUND = "I could not find this in the indexed contracts."
REF = re.compile(r"\[(\d+)\]")

SYSTEM_PROMPT = (
    "You are a contract analyst. Answer ONLY from the numbered contract excerpts. "
    "After every sentence, cite the excerpt(s) it relies on, like [1] or [2][3]. "
    "Do not use outside knowledge. If the excerpts do not answer the question, reply exactly: NOT_FOUND. "
    "Write complete sentences that restate the relevant facts (who, what, when). Be concise: at most 4 sentences."
)

# Used to widen a query when nothing relevant was found and no LLM is available.
LEGAL_SYNONYMS = {
    "pay": "payment invoice fees due", "paid": "payment invoice fees", "cost": "fees charges price",
    "end": "termination terminate expiry", "cancel": "termination terminate", "quit": "termination",
    "secret": "confidential information", "private": "confidential information",
    "sue": "liability indemnification claims", "damages": "liability indemnify",
    "law": "governing law jurisdiction", "court": "jurisdiction dispute resolution",
    "renew": "renewal term auto-renew", "length": "term duration", "long": "term duration period",
    "notice": "notice written notify", "own": "intellectual property ownership", "ip": "intellectual property",
}


class RAGState(TypedDict, total=False):
    question: str
    contract_ids: list[str] | None
    query: str
    attempt: int
    candidates: list[Candidate]
    evidence: list[Candidate]
    answer: str
    removed: list[str]
    supported: bool
    abstained: bool
    trace: list[str]


def split_sentences(text: str) -> list[str]:
    # Move citations that follow the full stop in front of it: "... days. [1]" -> "... days [1]."
    text = re.sub(r"([.!?])\s*((?:\[\d+\]\s*)+)", lambda m: " " + m.group(2).strip() + m.group(1) + " ", text.strip())
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(\"'])", text) if s.strip()]


def best_sentence(clause: str, query: str) -> str:
    sentences = [s for s in re.split(r"(?<=[.;])\s+|\n+", clause) if len(s.split()) >= 4] or [clause]
    q = set(tokenize(query))
    return max(sentences, key=lambda s: len(q & set(tokenize(s))) / (1 + 0.01 * len(s)))


def build_graph(index, reranker, llm, settings, clause_label: Callable[[str], str]):
    def retrieve(state: RAGState) -> RAGState:
        query = state.get("query") or state["question"]
        pool = index.search(query, settings.bm25_k, settings.dense_k, state.get("contract_ids"))[:40]
        scores = reranker.score(state["question"], [c.text for c in pool])
        for c, s in zip(pool, scores):
            c.rerank_score = s
        top = sorted(pool, key=lambda c: -(c.rerank_score or 0))[: settings.rerank_top_n]
        msg = f"retriever: query={query!r} -> {len(pool)} hybrid candidates, top {len(top)} after rerank"
        return {"candidates": top, "trace": state.get("trace", []) + [msg]}

    def verify_clauses(state: RAGState) -> RAGState:
        kept = [c for c in state["candidates"] if (c.rerank_score or 0) >= settings.min_evidence_score]
        msg = f"clause verifier: kept {len(kept)}/{len(state['candidates'])} (score >= {settings.min_evidence_score})"
        return {"evidence": kept, "trace": state["trace"] + [msg]}

    def route(state: RAGState) -> str:
        if state["evidence"]:
            return "generate"
        return "rewrite_query" if state.get("attempt", 1) < settings.max_retrieval_attempts else "abstain"

    def rewrite_query(state: RAGState) -> RAGState:
        question = state["question"]
        if llm is not None:
            query = llm.chat([
                {"role": "system", "content": "Rewrite the user's question as a short search query using the "
                                              "wording a commercial contract would use. Reply with the query only."},
                {"role": "user", "content": question},
            ]).strip().splitlines()[0].strip(" \"'")[:300]
        else:
            extra = [LEGAL_SYNONYMS[t] for t in tokenize(question) if t in LEGAL_SYNONYMS]
            query = " ".join([question] + extra)
        return {"query": query, "attempt": state.get("attempt", 1) + 1,
                "trace": state["trace"] + [f"query rewriter: {query!r}"]}

    def extractive(evidence: list[Candidate], question: str) -> str:
        parts = []
        for n, c in enumerate(evidence[:3], start=1):
            sentence = best_sentence(c.text, question).rstrip(" .;")
            if sentence not in " ".join(parts):
                parts.append(f"{sentence} [{n}].")
        return " ".join(parts)

    def generate(state: RAGState) -> RAGState:
        evidence = state["evidence"]
        if llm is None:
            answer, mode = extractive(evidence, state["question"]), "extractive"
        else:
            sources = "\n\n".join(f"[{n}] ({clause_label(c.clause_id)})\n{c.text}" for n, c in enumerate(evidence, 1))
            answer = llm.chat([
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Excerpts:\n{sources}\n\nQuestion: {state['question']}"},
            ])
            mode = llm.name
            if "NOT_FOUND" not in answer and len(tokenize(REF.sub("", answer))) < 2:
                # Degenerate output such as "[1]": quote the top clauses instead.
                answer, mode = extractive(evidence[:1], state["question"]), f"{llm.name} -> extractive fallback"
        return {"answer": answer, "trace": state["trace"] + [f"answer writer ({mode}): {len(answer)} chars"]}

    def check_answer(state: RAGState) -> RAGState:
        evidence = state["evidence"]
        if "NOT_FOUND" in state["answer"]:
            return {"answer": NOT_FOUND, "supported": False, "abstained": True, "removed": [],
                    "trace": state["trace"] + ["answer checker: writer reported NOT_FOUND"]}
        def support(claim: str, texts: list[str]) -> list[float]:
            if len(tokenize(claim)) >= 4:
                return reranker.score(claim, texts)
            # A fragment like "Within 72 hours." is checked together with the question it answers, and its own
            # words must also appear in the clause, so the question alone cannot vouch for an invented fragment.
            in_context = reranker.score(f"{state['question']} {claim}", texts)
            overlap = LexicalReranker().score(claim, texts)
            return [score if share >= 0.5 else 0.0 for score, share in zip(in_context, overlap)]

        kept, removed, auto_cited = [], [], 0
        for sentence in split_sentences(state["answer"]):
            refs = [int(r) for r in REF.findall(sentence) if 1 <= int(r) <= len(evidence)]
            claim = REF.sub("", sentence).strip()
            if not refs:
                # Small LLMs sometimes forget the citation: cite the best clause if it truly supports the claim.
                scores = support(claim, [c.text for c in evidence])
                best = max(range(len(evidence)), key=lambda i: scores[i])
                if scores[best] >= settings.min_support_score:
                    kept.append(f"{claim.rstrip('.')} [{best + 1}].")
                    auto_cited += 1
                else:
                    removed.append(sentence)
                continue
            best_support = max(support(claim, [evidence[r - 1].text for r in refs]))
            (kept if best_support >= settings.min_support_score else removed).append(sentence)
        msg = (f"answer checker: kept {len(kept)} sentence(s) ({auto_cited} auto-cited), "
               f"removed {len(removed)} unsupported")
        if not kept:
            return {"answer": NOT_FOUND, "supported": False, "abstained": True, "removed": removed,
                    "trace": state["trace"] + [msg]}
        return {"answer": " ".join(kept), "supported": True, "abstained": False, "removed": removed,
                "trace": state["trace"] + [msg]}

    def abstain(state: RAGState) -> RAGState:
        return {"answer": NOT_FOUND, "supported": False, "abstained": True, "removed": [],
                "trace": state["trace"] + ["abstain: no relevant clause found"]}

    def timed(fn):
        def run(state: RAGState) -> RAGState:
            started = time.perf_counter()
            update = fn(state)
            if update.get("trace"):
                update["trace"][-1] += f" ({(time.perf_counter() - started) * 1000:.0f} ms)"
            return update
        return run

    graph = StateGraph(RAGState)
    for name, fn in [("retrieve", retrieve), ("verify_clauses", verify_clauses), ("rewrite_query", rewrite_query),
                     ("generate", generate), ("check_answer", check_answer), ("abstain", abstain)]:
        graph.add_node(name, timed(fn))
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "verify_clauses")
    graph.add_conditional_edges("verify_clauses", route, ["generate", "rewrite_query", "abstain"])
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", "check_answer")
    graph.add_edge("check_answer", END)
    graph.add_edge("abstain", END)
    return graph.compile()
