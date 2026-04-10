from typing import List, Optional

from pydantic import BaseModel, Field


class AnalysisRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    session_id: Optional[str] = Field(default="default")


class RiskAnalysisResponse(BaseModel):
    summary: str
    risks: List[str]
    severity_score: str
    recommendations: List[str]
    confidence_score: Optional[float] = None
    evaluation: Optional["ResponseEvaluation"] = None


class UploadResponse(BaseModel):
    message: str
    filename: str
    chunks_indexed: int


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str


class DocumentItem(BaseModel):
    filename: str
    uploaded_at: str
    chunks_indexed: int


class StatsResponse(BaseModel):
    documents_count: int
    indexed_chunks: int
    provider: str
    model_name: str
    collection: str


class AnalysisHistoryItem(BaseModel):
    query: str
    severity_score: str
    confidence_score: Optional[float] = None
    evaluation_score: Optional[float] = None
    created_at: str


class AnalysisHistoryResponse(BaseModel):
    session_id: str
    items: List[AnalysisHistoryItem]


class ResponseEvaluation(BaseModel):
    groundedness: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    actionability: int = Field(ge=1, le=5)
    reasoning_quality: int = Field(ge=1, le=5)
    overall_score: float = Field(ge=0, le=100)
    rationale: str
