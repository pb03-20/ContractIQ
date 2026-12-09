"""FastAPI service. Model inference runs in worker threads so the event loop stays responsive."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from .. import __version__
from ..ingest import SUPPORTED_EXTENSIONS, UnsupportedDocument
from ..schemas import Answer, AskRequest, ContractSummary, Obligation, Violation
from ..service import ContractIQ

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def create_app(service: ContractIQ | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.svc = service or await run_in_threadpool(ContractIQ)
        yield

    app = FastAPI(title="ContractIQ", version=__version__, lifespan=lifespan)

    def svc(request: Request) -> ContractIQ:
        return request.app.state.svc

    def require_contract(request: Request, contract_id: str) -> None:
        if svc(request).get_contract(contract_id) is None:
            raise HTTPException(404, "Contract not found")

    @app.get("/health")
    async def health(request: Request):
        return {"status": "ok", "version": __version__, "contracts": len(svc(request).contracts()),
                "models": svc(request).model_info}

    @app.post("/contracts", response_model=ContractSummary, status_code=201)
    async def upload(request: Request, file: UploadFile = File(...), name: str | None = Form(None)):
        filename = file.filename or "contract.txt"
        if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(415, f"Unsupported file type. Allowed: {sorted(SUPPORTED_EXTENSIONS)}")
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File too large")
        if not data:
            raise HTTPException(400, "Empty file")
        try:
            return await run_in_threadpool(svc(request).ingest, data, filename, name)
        except UnsupportedDocument as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/contracts", response_model=list[ContractSummary])
    async def list_contracts(request: Request):
        return svc(request).contracts()

    @app.get("/contracts/{contract_id}/obligations", response_model=list[Obligation])
    async def obligations(request: Request, contract_id: str):
        require_contract(request, contract_id)
        return svc(request).obligations(contract_id)

    @app.get("/contracts/{contract_id}/violations", response_model=list[Violation])
    async def violations(request: Request, contract_id: str):
        require_contract(request, contract_id)
        return svc(request).violations(contract_id)

    @app.post("/ask", response_model=Answer)
    async def ask(request: Request, body: AskRequest):
        for contract_id in body.contract_ids or []:
            require_contract(request, contract_id)
        return await run_in_threadpool(svc(request).ask, body.question, body.contract_ids)

    return app


app = create_app()
