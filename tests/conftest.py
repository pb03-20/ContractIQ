from pathlib import Path

import pytest

from contractiq.config import Settings
from contractiq.retrieval import HashingEmbedder, LexicalReranker
from contractiq.service import ContractIQ

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "data" / "contracts"


@pytest.fixture
def settings(tmp_path):
    s = Settings()
    s.database_url = f"sqlite:///{tmp_path}/test.db"
    s.index_dir = tmp_path / "index"
    s.rules_path = ROOT / "configs" / "rules.yaml"
    s.embedder, s.reranker, s.llm_backend = "hashing", "lexical", "extractive"
    s.min_evidence_score = 0.3
    return s


@pytest.fixture
def svc(settings):
    service = ContractIQ(settings, embedder=HashingEmbedder(), reranker=LexicalReranker(), llm=None)
    msa = service.ingest((CONTRACTS / "master_services_agreement.md").read_bytes(), "master_services_agreement.md")
    nda = service.ingest((CONTRACTS / "mutual_nda.md").read_bytes(), "mutual_nda.md")
    service.ids = {"msa": msa.id, "nda": nda.id}
    return service
