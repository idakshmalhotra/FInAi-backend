import logging
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .agent import FinancialRiskAgent
from .config import UPLOAD_DIR, VECTORSTORE_DIR, settings
from .rag import RAGService
from .schemas import (
    AnalysisHistoryItem,
    AnalysisHistoryResponse,
    AnalysisRequest,
    DocumentItem,
    HealthResponse,
    RiskAnalysisResponse,
    StatsResponse,
    UploadResponse,
)

logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title=settings.app_name, version=settings.app_version)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy initialization to defer errors until first use
_rag_service = None
_agent = None

def get_rag_service():
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService(
            persist_directory=VECTORSTORE_DIR,
            collection_name=settings.chroma_collection,
            provider=settings.provider(),
            embedding_model=settings.embedding_model,
            api_key=settings.active_api_key(),
        )
    return _rag_service

def get_agent():
    global _agent
    if _agent is None:
        _agent = FinancialRiskAgent(
            provider=settings.provider(),
            model_name=settings.model_name,
            api_key=settings.active_api_key(),
            rag_service=get_rag_service(),
        )
    return _agent

uploaded_documents: List[DocumentItem] = []
analysis_history: Dict[str, List[AnalysisHistoryItem]] = defaultdict(list)

logger.info("Configured LLM provider=%s model=%s", settings.provider(), settings.model_name)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", app=settings.app_name, version=settings.app_version)


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".pdf", ".csv"}:
        raise HTTPException(status_code=400, detail="Only PDF and CSV files are supported")

    saved_name = f"{uuid.uuid4()}_{file.filename}"
    destination = UPLOAD_DIR / saved_name

    max_bytes = settings.upload_max_bytes()
    current_size = 0
    with destination.open("wb") as out_file:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            current_size += len(chunk)
            if current_size > max_bytes:
                out_file.close()
                destination.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"File too large. Maximum allowed size is {settings.upload_max_mb} MB.",
                )
            out_file.write(chunk)

    try:
        chunk_count = get_rag_service().ingest_file(destination)
    except Exception as exc:
        logger.exception("Failed to ingest uploaded file")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    uploaded_documents.insert(
        0,
        DocumentItem(
            filename=saved_name,
            uploaded_at=datetime.now(timezone.utc).isoformat(),
            chunks_indexed=chunk_count,
        ),
    )

    return UploadResponse(
        message="File uploaded and indexed successfully",
        filename=saved_name,
        chunks_indexed=chunk_count,
    )


@app.post("/analyze", response_model=RiskAnalysisResponse)
def analyze_risk(payload: AnalysisRequest) -> RiskAnalysisResponse:
    if not get_rag_service().has_documents():
        raise HTTPException(status_code=400, detail="No documents indexed. Upload a PDF/CSV first.")

    try:
        session_id = payload.session_id or "default"
        result = get_agent().analyze(query=payload.query, session_id=session_id)
        analysis_history[session_id].insert(
            0,
            AnalysisHistoryItem(
                query=payload.query,
                severity_score=result.severity_score,
                confidence_score=result.confidence_score,
                evaluation_score=(result.evaluation.overall_score if result.evaluation else None),
                created_at=datetime.now(timezone.utc).isoformat(),
            ),
        )
        analysis_history[session_id] = analysis_history[session_id][:20]
        return result
    except Exception as exc:
        logger.exception("Analysis pipeline failed")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc


@app.get("/documents", response_model=List[DocumentItem])
def list_documents() -> List[DocumentItem]:
    return uploaded_documents[:20]


@app.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    return StatsResponse(
        documents_count=len(uploaded_documents),
        indexed_chunks=get_rag_service().total_chunks(),
        provider=settings.provider(),
        model_name=settings.model_name,
        collection=settings.chroma_collection,
    )


@app.get("/history/{session_id}", response_model=AnalysisHistoryResponse)
def history(session_id: str) -> AnalysisHistoryResponse:
    return AnalysisHistoryResponse(session_id=session_id, items=analysis_history.get(session_id, []))
