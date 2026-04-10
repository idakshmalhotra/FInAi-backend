import json
import logging

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from .prompts import EVALUATION_PROMPT
from .schemas import ResponseEvaluation, RiskAnalysisResponse

logger = logging.getLogger(__name__)


class _EvaluationOutput(BaseModel):
    groundedness: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    actionability: int = Field(ge=1, le=5)
    reasoning_quality: int = Field(ge=1, le=5)
    overall_score: float = Field(ge=0, le=100)
    rationale: str


class ResponseEvaluator:
    """Scores response quality for observability and guardrails."""

    def __init__(self, llm: BaseChatModel) -> None:
        self.eval_llm = llm.with_structured_output(_EvaluationOutput)

    def evaluate(
        self,
        query: str,
        context: str,
        response: RiskAnalysisResponse,
    ) -> ResponseEvaluation:
        try:
            payload = json.dumps(response.model_dump(), ensure_ascii=False)
            prompt = EVALUATION_PROMPT.format(query=query, context=context, response=payload)
            scored = self.eval_llm.invoke(prompt)
            return ResponseEvaluation(
                groundedness=scored.groundedness,
                completeness=scored.completeness,
                actionability=scored.actionability,
                reasoning_quality=scored.reasoning_quality,
                overall_score=round(float(scored.overall_score), 2),
                rationale=scored.rationale,
            )
        except Exception:
            logger.exception("Evaluation failed, falling back to heuristic evaluator")
            return self._heuristic(response)

    def _heuristic(self, response: RiskAnalysisResponse) -> ResponseEvaluation:
        risk_count = len(response.risks or [])
        rec_count = len(response.recommendations or [])

        groundedness = 4 if response.summary else 2
        completeness = 5 if risk_count >= 3 else 3
        actionability = 5 if rec_count >= 3 else 3
        reasoning_quality = 4 if response.severity_score else 2
        overall = ((groundedness + completeness + actionability + reasoning_quality) / 20) * 100

        return ResponseEvaluation(
            groundedness=groundedness,
            completeness=completeness,
            actionability=actionability,
            reasoning_quality=reasoning_quality,
            overall_score=round(overall, 2),
            rationale="Heuristic fallback evaluation based on response structure and coverage.",
        )
