"""API / output models."""
from datetime import datetime

from pydantic import BaseModel, Field


class ContractSummary(BaseModel):
    id: str
    name: str
    filename: str
    pages: int
    clauses: int
    created_at: datetime


class Citation(BaseModel):
    ref: int  # the [n] used in the answer text
    clause_id: str
    contract_id: str
    contract_name: str
    section: str
    heading: str
    page: int
    quote: str


class Answer(BaseModel):
    question: str
    answer: str
    supported: bool  # every remaining sentence is backed by a cited clause
    abstained: bool = False  # nothing reliable found, so no answer was given
    citations: list[Citation] = Field(default_factory=list)
    removed_sentences: list[str] = Field(default_factory=list)  # dropped by the answer checker
    trace: list[str] = Field(default_factory=list)  # which agents ran and what they decided
    latency_ms: float = 0.0


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    contract_ids: list[str] | None = None


class Obligation(BaseModel):
    contract_id: str
    clause_id: str
    section: str
    page: int
    party: str
    kind: str  # obligation | prohibition
    text: str
    deadline: str | None = None


class Violation(BaseModel):
    rule_id: str
    severity: str
    message: str
    contract_id: str
    clause_id: str | None = None
    section: str | None = None
    page: int | None = None
    evidence: str | None = None
