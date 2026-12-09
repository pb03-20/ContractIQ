# ContractIQ

Agentic RAG and contract intelligence engine. ContractIQ reads company contracts, answers questions with
citations to the exact clause, lists each party's obligations and deadlines, and flags clauses that break
company policy.

**Stack:** Python · LangGraph · Hugging Face (Transformers, sentence-transformers) · FAISS · BGE embeddings ·
BGE cross-encoder reranker · BM25 · FastAPI · PostgreSQL (SQLAlchemy)

> Status: basic version. The full pipeline runs end to end with real models. It has only been evaluated on a
> small synthetic sample set; the benchmark targets below are not yet measured.

## How it works

```
upload (PDF / TXT / MD)
  -> parse pages -> split into clauses by numbered headings (section, title, page, char offsets)
  -> store in PostgreSQL / SQLite  +  index: BM25 (keywords) and FAISS over BGE embeddings (meaning)

question
  -> LangGraph agents:
       retriever       hybrid BM25 + dense search, fused with reciprocal rank fusion,
                       reranked by the BGE cross-encoder
       clause verifier keeps only clauses the reranker scores as relevant
       query rewriter  if nothing relevant: rewrites the question in contract language and retries once
       answer writer   LLM answer that must cite clauses as [1], [2]...
       answer checker  drops any sentence its cited clause does not support; auto-cites supported
                       uncited sentences; abstains if nothing survives
  -> answer + citations (contract, section, heading, page, exact quote) + agent trace + timings
```

Obligations are extracted per clause (who must / must not do what, and any deadline). Policy checks come from
`configs/rules.yaml` (required clauses, forbidden terms, maximum payment days); edit it without touching code.

### Models (all from Hugging Face, all configurable)

| Role | Default |
|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Reranker / support checker | `BAAI/bge-reranker-base` |
| Answer LLM | `Qwen/Qwen2.5-1.5B-Instruct` (local), or any chat model via the HF Inference API |

`CONTRACTIQ_LLM_BACKEND=extractive` runs without an LLM: answers are quoted straight from the best clauses.

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/contracts` | upload a contract (multipart `file`, optional `name`) |
| `GET` | `/contracts` | list contracts |
| `POST` | `/ask` | `{"question": "...", "contract_ids": [...]}` -> cited answer |
| `GET` | `/contracts/{id}/obligations` | obligations and prohibitions with deadlines |
| `GET` | `/contracts/{id}/violations` | policy-rule violations with evidence |
| `GET` | `/health` | status and loaded models |

Interactive docs at `/docs`.

Example answer (abridged):

```json
{
  "answer": "Customer shall pay each undisputed invoice within 90 days of receipt [1].",
  "supported": true,
  "abstained": false,
  "citations": [{"ref": 1, "contract_name": "Master Services Agreement", "section": "3.2",
                 "heading": "Fees and Payment", "page": 1,
                 "quote": "Customer shall pay each undisputed invoice within 90 days of receipt."}],
  "trace": ["retriever: ... (610 ms)", "clause verifier: kept 2/5 ...", "answer writer ...", "answer checker ..."]
}
```

## Running it

### Docker (API + PostgreSQL)

```bash
docker compose up --build
curl -F "file=@data/contracts/master_services_agreement.md" http://localhost:8000/contracts
```

### Without Docker

Everything (Python, packages, model downloads, caches) stays inside the project folder.

```bash
mkdir -p .local && curl -sSfL https://github.com/astral-sh/uv/releases/download/0.5.11/uv-x86_64-unknown-linux-musl.tar.gz | tar -xz -C .local
source .local/env.sh            # points HOME, HF cache, uv cache and PATH into the project
uv python install 3.10 && uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match -e ".[ml,hf-api,postgres,dev]"
./run.sh                        # http://127.0.0.1:8020/docs  (SQLite by default)
```

Set `CONTRACTIQ_DATABASE_URL=postgresql+psycopg2://user:pass@host/contractiq` to use PostgreSQL.

### CLI

```bash
contractiq ingest data/contracts/*.md
contractiq ask "What are the payment terms?"
contractiq report <contract_id>     # obligations + violations as JSON
```

## Evaluation

```bash
python -m eval.evaluate                          # sample set in eval/questions.jsonl
python -m eval.evaluate --questions my.jsonl --contracts my_contracts/
```

Reports Recall@5 and MRR@10 for retrieval, answer accuracy, abstention accuracy on unanswerable questions,
how many answers needed unsupported sentences removed, and p50/p95 latency. The question format is documented
in `eval/evaluate.py`.

Result on the bundled sample (2 synthetic contracts, 14 questions, CPU only, shared server):
Recall@5 1.0, MRR@10 1.0, answer accuracy 12/12, abstention 2/2, p95 latency 8.5 s. This set is far too small
and easy to say anything about real accuracy; it shows the pipeline works.

### Targets (not yet measured)

- Recall@5 93%, MRR@10 0.89 on real contracts
- 40% fewer unsupported answers than a plain RAG baseline
- 92% correct answers on 500+ domain questions, p95 under 5 s

## Configuration

Environment variables (prefix `CONTRACTIQ_`), defaults in `contractiq/config.py`:

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | `sqlite:///data/contractiq.db` | PostgreSQL or SQLite |
| `INDEX_DIR` | `data/index` | BM25/FAISS index files |
| `EMBEDDER` / `EMBED_MODEL` | `bge` / `BAAI/bge-small-en-v1.5` | `hashing` = no model, for tests |
| `RERANKER` / `RERANKER_MODEL` | `cross-encoder` / `BAAI/bge-reranker-base` | `lexical` = no model |
| `LLM_BACKEND` / `LLM_MODEL` | `hf-local` / `Qwen/Qwen2.5-1.5B-Instruct` | `hf-api` (needs `HF_TOKEN`) or `extractive` |
| `MIN_EVIDENCE_SCORE` | `0.01` | reranker score a clause needs to count as evidence |
| `MIN_SUPPORT_SCORE` | `0.30` | score an answer sentence needs against its cited clause |
| `TORCH_THREADS` | `16` | fewer threads is much faster on a busy shared CPU |

## Tests

```bash
pytest          # 12 tests, no model downloads (hashing embedder, lexical reranker, scripted LLMs)
```

## Known limitations

- The answer checker is conservative: it uses the cross-encoder as a support signal, not true entailment.
  For example, "there is no cap" is not recognised as supported by "accepts unlimited liability", so that
  question abstains.
- Clause splitting relies on numbered headings; unusual layouts and scanned PDFs (no text layer) need work.
- The PostgreSQL path uses standard SQLAlchemy but was only exercised with SQLite during development.
- On CPU the LLM dominates latency (2-8 s per answer); a GPU or a hosted model is needed for the p95 target.
