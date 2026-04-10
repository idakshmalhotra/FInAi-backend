import json
import logging
import math
from typing import List

from langchain.tools import Tool
from langchain_core.language_models.chat_models import BaseChatModel

from .rag import RAGService

logger = logging.getLogger(__name__)


def _safe_float(raw: str) -> float:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


class FinancialToolsFactory:
    """Creates reusable tools for the agent runtime."""

    def __init__(self, rag_service: RAGService, llm: BaseChatModel) -> None:
        self.rag_service = rag_service
        self.llm = llm

    def risk_scoring_tool(self) -> Tool:
        def score_financial_risk(payload: str) -> str:
            """Compute a basic risk score from financial indicators."""
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                return "Invalid JSON. Provide: debt_to_equity, current_ratio, cash_flow_coverage, volatility_index"

            debt_to_equity = _safe_float(data.get("debt_to_equity", 1.0))
            current_ratio = _safe_float(data.get("current_ratio", 1.0))
            cash_flow_coverage = _safe_float(data.get("cash_flow_coverage", 1.0))
            volatility_index = _safe_float(data.get("volatility_index", 1.0))

            risk = (
                min(debt_to_equity / 3.0, 1.0) * 35
                + max(0.0, (1.5 - current_ratio) / 1.5) * 20
                + max(0.0, (1.2 - cash_flow_coverage) / 1.2) * 25
                + min(volatility_index / 80.0, 1.0) * 20
            )
            normalized = round(min(max(risk, 0), 100), 2)

            if normalized >= 70:
                band = "high"
            elif normalized >= 40:
                band = "moderate"
            else:
                band = "low"

            return json.dumps(
                {
                    "risk_score": normalized,
                    "risk_band": band,
                    "inputs": {
                        "debt_to_equity": debt_to_equity,
                        "current_ratio": current_ratio,
                        "cash_flow_coverage": cash_flow_coverage,
                        "volatility_index": volatility_index,
                    },
                }
            )

        return Tool(
            name="financial_risk_scoring",
            description=(
                "Estimate financial risk. Input JSON with debt_to_equity, current_ratio, "
                "cash_flow_coverage, volatility_index."
            ),
            func=score_financial_risk,
        )

    def calculator_tool(self) -> Tool:
        def calculate(expression: str) -> str:
            """Safely evaluate arithmetic expressions."""
            allowed = set("0123456789+-*/(). %")
            if any(ch not in allowed for ch in expression):
                return "Unsupported characters in expression."

            try:
                result = eval(expression, {"__builtins__": {}}, {"sqrt": math.sqrt})
                return str(result)
            except Exception as exc:  # pragma: no cover - defensive branch
                logger.exception("Calculator tool failed")
                return f"Calculation error: {exc}"

        return Tool(
            name="financial_calculator",
            description="Evaluate arithmetic expressions for financial calculations.",
            func=calculate,
        )

    def retrieval_tool(self) -> Tool:
        def retrieve_context(query: str) -> str:
            """Retrieve top semantic matches from indexed financial documents."""
            return self.rag_service.get_relevant_context(query, k=4)

        return Tool(
            name="financial_retriever",
            description="Retrieve relevant chunks from ingested financial documents.",
            func=retrieve_context,
        )

    def summarizer_tool(self) -> Tool:
        def summarize_financial_text(text: str) -> str:
            """Summarize financial text in concise executive language."""
            prompt = (
                "Summarize the following financial content in <=120 words with focus on "
                "risk exposure, liquidity, and operational concerns:\n\n"
                f"{text}"
            )
            return self.llm.invoke(prompt).content

        return Tool(
            name="financial_summarizer",
            description="Create concise financial summaries from raw text.",
            func=summarize_financial_text,
        )

    def build(self) -> List[Tool]:
        return [
            self.risk_scoring_tool(),
            self.calculator_tool(),
            self.summarizer_tool(),
            self.retrieval_tool(),
        ]
