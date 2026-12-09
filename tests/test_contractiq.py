import fitz
import pytest
from fastapi.testclient import TestClient

from contractiq.agents.graph import NOT_FOUND, split_sentences
from contractiq.api.main import create_app
from contractiq.ingest import UnsupportedDocument, chunk, parse
from contractiq.retrieval import HashingEmbedder, LexicalReranker
from contractiq.service import ContractIQ

from conftest import CONTRACTS


def test_chunking_keeps_sections_and_pages():
    doc = parse(b"Preamble text.\n1. Payment\n1.1 Pay within 30 days.\n\f2. Term\n2.1 Two years.\n", "c.txt")
    chunks = chunk(doc)
    assert [(c.section, c.heading, c.page) for c in chunks] == [
        ("preamble", "Preamble", 1), ("1.1", "Payment", 1), ("2.1", "Term", 2)]


def test_pdf_ingest_and_bad_files():
    pdf = fitz.open()
    pdf.new_page().insert_text((72, 72), "1. Fees\n1.1 Customer shall pay within 45 days.")
    chunks = chunk(parse(pdf.tobytes(), "c.pdf"))
    assert chunks[-1].section == "1.1" and "45 days" in chunks[-1].text
    with pytest.raises(UnsupportedDocument):
        parse(b"x", "c.docx")
    with pytest.raises(UnsupportedDocument):
        parse(b"   ", "c.txt")


def test_split_sentences_moves_trailing_citations():
    assert split_sentences("Pay in 90 days. [1] It renews [2].") == ["Pay in 90 days [1].", "It renews [2]."]


def test_hybrid_search_finds_payment_clause(svc):
    hits = svc.index.search("How many days does the customer have to pay an invoice?", contract_ids=[svc.ids["msa"]])
    top = [svc._clauses[h.clause_id].section for h in hits[:5]]
    assert "3.2" in top


def test_ask_returns_cited_supported_answer(svc):
    answer = svc.ask("Within how many days must the customer pay an invoice?", [svc.ids["msa"]])
    assert answer.supported and not answer.abstained
    assert "90 days" in answer.answer
    assert any(c.section == "3.2" and "90 days" in c.quote for c in answer.citations)
    assert [t.split(":")[0] for t in answer.trace][:2] == ["retriever", "clause verifier"]


def test_ask_abstains_when_nothing_relevant(svc):
    answer = svc.ask("What is the office parking allocation for visiting engineers?")
    assert answer.abstained and answer.answer == NOT_FOUND and not answer.citations
    assert any(t.startswith("query rewriter") for t in answer.trace)


class LyingLLM:
    """Writes one supported and one invented sentence, to exercise the answer checker."""

    name = "lying-llm"

    def chat(self, messages):
        if "Rewrite" in messages[0]["content"]:
            return "payment terms"
        return "The customer must pay invoices within 90 days [1]. The supplier also provides free catering [1]."


def test_answer_checker_removes_unsupported_sentences(settings):
    svc = ContractIQ(settings, embedder=HashingEmbedder(), reranker=LexicalReranker(), llm=LyingLLM())
    cid = svc.ingest((CONTRACTS / "master_services_agreement.md").read_bytes(), "msa.md").id
    answer = svc.ask("Within how many days must the customer pay an invoice?", [cid])
    assert "catering" not in answer.answer and "90 days" in answer.answer
    assert answer.removed_sentences and answer.supported


def test_obligations(svc):
    obligations = svc.obligations(svc.ids["msa"])
    by_section = {o.section: o for o in obligations}
    assert by_section["3.2"].party.startswith("Customer") and by_section["3.2"].deadline == "within 90 days of receipt"
    assert by_section["8.1"].deadline.startswith("within 72 hours")
    nda = svc.obligations(svc.ids["nda"])
    assert any(o.kind == "prohibition" and o.section == "3.2" for o in nda)
    assert not any("governed by" in o.text for o in obligations)


def test_rule_violations(svc):
    msa = {v.rule_id for v in svc.violations(svc.ids["msa"])}
    nda = {v.rule_id for v in svc.violations(svc.ids["nda"])}
    assert {"payment-terms-max-60", "auto-renewal-needs-notice"} <= msa
    assert "liability-cap-required" not in msa and "no-unlimited-liability" not in msa
    assert {"no-unlimited-liability", "liability-cap-required"} <= nda
    payment = next(v for v in svc.violations(svc.ids["msa"]) if v.rule_id == "payment-terms-max-60")
    assert payment.section == "3.2" and "90 days" in payment.evidence


def test_index_persists_across_restarts(svc, settings):
    again = ContractIQ(settings, embedder=HashingEmbedder(), reranker=LexicalReranker(), llm=None)
    assert len(again.index.ids) == len(svc.index.ids) and len(again.contracts()) == 2


def test_api(svc):
    with TestClient(create_app(svc)) as client:
        assert client.get("/health").json()["contracts"] == 2
        files = {"file": ("sla.txt", b"1. Support\n1.1 Supplier shall respond within 4 hours.", "text/plain")}
        created = client.post("/contracts", files=files)
        assert created.status_code == 201 and created.json()["clauses"] == 1
        assert len(client.get("/contracts").json()) == 3
        body = client.post("/ask", json={"question": "What are the payment terms?",
                                         "contract_ids": [svc.ids["msa"]]}).json()
        assert body["citations"] and body["citations"][0]["contract_name"] == "Master Services Agreement"
        assert client.get(f"/contracts/{svc.ids['nda']}/violations").status_code == 200
        assert client.get(f"/contracts/{svc.ids['nda']}/obligations").status_code == 200
        assert client.get("/contracts/nope/violations").status_code == 404
        assert client.post("/contracts", files={"file": ("a.exe", b"x", "x")}).status_code == 415
        assert client.post("/ask", json={"question": "hi", "contract_ids": ["nope"]}).status_code == 422


class ForgetfulLLM:
    name = "forgetful-llm"

    def chat(self, messages):
        return "Customer shall pay each undisputed invoice within 90 days of receipt. The moon is cheese."


def test_answer_checker_auto_cites_supported_uncited_sentence(settings):
    svc = ContractIQ(settings, embedder=HashingEmbedder(), reranker=LexicalReranker(), llm=ForgetfulLLM())
    cid = svc.ingest((CONTRACTS / "master_services_agreement.md").read_bytes(), "msa.md").id
    answer = svc.ask("Within how many days must the customer pay an invoice?", [cid])
    assert answer.answer.endswith("[1].") and "moon" not in answer.answer
    assert answer.citations and answer.citations[0].section == "3.2"
    assert any("1 auto-cited" in t for t in answer.trace)
