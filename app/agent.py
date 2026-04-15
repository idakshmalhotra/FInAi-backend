import json
import logging
from collections import defaultdict
from typing import Dict, List

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from .evaluation import ResponseEvaluator
from .prompts import PLANNING_PROMPT, STRUCTURING_PROMPT, SYSTEM_PROMPT
from .rag import RAGService
from .schemas import RiskAnalysisResponse
from .tools import FinancialToolsFactory

logger = logging.getLogger(__name__)


class StructuredRiskOutput(BaseModel):
    summary: str = Field(description="Executive summary of financial state")
    risks: List[str] = Field(description="List of top financial risks")
    severity_score: str = Field(description="Severity score with rationale, e.g., 74/100 (High)")
    recommendations: List[str] = Field(description="Actionable, prioritized recommendations")


class ReasoningPlan(BaseModel):
    steps: List[str] = Field(description="Ordered reasoning steps")


class FinancialRiskAgent:
    """Coordinates tool-calling reasoning and returns structured risk analysis."""

    def __init__(self, provider: str, model_name: str, api_key: str, rag_service: RAGService) -> None:
        provider = provider.lower().strip()
        self.provider = provider
        self.supports_tool_calling = provider != "groq"
        if provider == "openai":
            self.llm = ChatOpenAI(
                model=model_name,
                openai_api_key=api_key,
                temperature=0.2,
            )
        elif provider == "gemini":
            gemini_model = model_name.strip()
            if gemini_model.startswith("models/"):
                gemini_model = gemini_model.split("/", 1)[1]
            self.llm = ChatGoogleGenerativeAI(
                model=gemini_model,
                google_api_key=api_key,
                temperature=0.2,
            )
        elif provider == "groq":
            self.llm = ChatOpenAI(
                model=model_name,
                openai_api_key=api_key,
                base_url="https://api.groq.com/openai/v1",
                temperature=0.2,
            )
        else:
            raise ValueError("Unsupported provider. Use 'openai', 'gemini', or 'groq'.")

        self.rag_service = rag_service
        self.session_history: Dict[str, List[BaseMessage]] = defaultdict(list)

        self.executor = None
        self.structured_llm = None
        self.plan_llm = None

        if self.supports_tool_calling:
            tools = FinancialToolsFactory(rag_service=rag_service, llm=self.llm).build()
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        SYSTEM_PROMPT,
                    ),
                    MessagesPlaceholder(variable_name="chat_history"),
                    ("human", "{input}"),
                    MessagesPlaceholder(variable_name="agent_scratchpad"),
                ]
            )
            agent = create_tool_calling_agent(self.llm, tools, prompt)

            self.executor = AgentExecutor(
                agent=agent,
                tools=tools,
                verbose=False,
                handle_parsing_errors=True,
                max_iterations=8,
                return_intermediate_steps=True,
            )

            self.structured_llm = self.llm.with_structured_output(StructuredRiskOutput)
            self.plan_llm = self.llm.with_structured_output(ReasoningPlan)
        self.evaluator = ResponseEvaluator(self.llm)

    def _parse_structured_output(self, raw_text: str) -> StructuredRiskOutput:
        text = raw_text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()

        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]

        payload = json.loads(text)
        return StructuredRiskOutput(**payload)

    def _estimate_confidence(self, query: str) -> float:
        """Generate a simple confidence estimate from retrieval quality."""
        try:
            scored = self.rag_service.similarity_search_with_scores(query, k=3)
        except Exception:
            return 0.4

        if not scored:
            return 0.35

        # Chroma returns distance-like scores; lower is better.
        transformed = [max(0.0, min(1.0, 1.0 / (1.0 + score))) for _, score in scored]
        confidence = sum(transformed) / len(transformed)
        return round(confidence, 2)

    def _truncate_text(self, text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "\n\n[Context truncated to fit model limits.]"

    def _is_retryable_groq_error(self, exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        if status_code is None and hasattr(exc, "response"):
            status_code = getattr(exc.response, "status_code", None)

        message = str(exc).lower()
        return (
            status_code in {413, 429}
            or "request_too_large" in message
            or "payload too large" in message
            or "rate_limit_exceeded" in message
            or "too many requests" in message
        )

    def _invoke_groq_with_context_fallback(self, query: str, plan_text: str, context: str) -> StructuredRiskOutput:
        # First pass: current adaptive context. Fallbacks progressively shrink prompt size.
        context_candidates = [
            context,
            self._truncate_text(context, 2800),
            self._truncate_text(context, 1600),
            self._truncate_text(context, 900),
        ]

        last_error: Exception | None = None
        for idx, candidate_context in enumerate(context_candidates, start=1):
            structured_prompt = (
                "You are a financial risk analyst. Return ONLY valid JSON matching this schema:\n"
                '{"summary":"string","risks":["string"],"severity_score":"string","recommendations":["string"]}\n\n'
                f"User query:\n{query}\n\n"
                f"Retrieved context:\n{candidate_context}\n\n"
                f"Reasoning plan:\n{plan_text}\n\n"
                "Write concise, evidence-based financial risk analysis."
            )
            try:
                raw = self.llm.invoke(structured_prompt)
                raw_text = raw.content if hasattr(raw, "content") else str(raw)
                return self._parse_structured_output(raw_text)
            except Exception as exc:
                last_error = exc
                if self.provider == "groq" and self._is_retryable_groq_error(exc) and idx < len(context_candidates):
                    logger.warning("Groq request failed (%s). Retrying with smaller context (attempt %s/%s).", exc, idx + 1, len(context_candidates))
                    continue
                raise

        raise RuntimeError(f"Groq fallback failed: {last_error}")

    def _adaptive_retrieval_params(self, query: str) -> tuple[int, int, int]:
        """Choose retrieval depth and context caps based on query complexity.

        Returns: (k_chunks, context_char_limit, eval_context_char_limit)
        """
        q_words = len(query.split())

        if self.provider == "groq":
            # Keep Groq requests compact to avoid 413/request_too_large on free tiers.
            if q_words < 10:
                return 3, 3200, 1400
            if q_words < 25:
                return 4, 4500, 1800
            return 5, 6000, 2200

        # More generous limits for providers with larger practical request windows.
        if q_words < 10:
            return 4, 10000, 6000
        if q_words < 25:
            return 6, 14000, 9000
        return 8, 18000, 12000

    def analyze(self, query: str, session_id: str = "default") -> RiskAnalysisResponse:
        chat_history = self.session_history[session_id]
        k_chunks, context_limit, eval_context_limit = self._adaptive_retrieval_params(query)
        context = self.rag_service.get_relevant_context(query, k=k_chunks)
        context = self._truncate_text(context, context_limit)

        plan_text = "1. Retrieve evidence\n2. Quantify risk\n3. Synthesize implications\n4. Recommend actions"
        if self.supports_tool_calling and self.plan_llm is not None:
            plan_prompt = PLANNING_PROMPT.format(query=query, context=context)
            try:
                reasoning_plan = self.plan_llm.invoke(plan_prompt)
                plan_text = "\n".join([f"{idx + 1}. {step}" for idx, step in enumerate(reasoning_plan.steps)])
            except Exception:
                logger.exception("Planning step failed, using fallback plan")

        if self.supports_tool_calling and self.executor is not None and self.structured_llm is not None:
            agent_input = (
                "User question:\n"
                f"{query}\n\n"
                "Reasoning plan:\n"
                f"{plan_text}\n\n"
                "Retrieved context:\n"
                f"{context}\n\n"
                "Use tools as needed, then provide a precise analysis."
            )

            result = self.executor.invoke({"input": agent_input, "chat_history": chat_history})
            freeform_analysis = result.get("output", "")
            intermediate_steps = result.get("intermediate_steps", [])

            formatted_steps = []
            for idx, step in enumerate(intermediate_steps, start=1):
                try:
                    action = getattr(step[0], "tool", "unknown_tool")
                    action_input = getattr(step[0], "tool_input", "")
                    observation = step[1]
                    formatted_steps.append(
                        f"Step {idx}: tool={action}; input={action_input}; observation={observation}"
                    )
                except Exception:
                    formatted_steps.append(f"Step {idx}: {step}")
            tool_trace = "\n".join(formatted_steps) if formatted_steps else "No tool steps captured."

            structured_prompt = STRUCTURING_PROMPT.format(
                query=query,
                plan=plan_text,
                tool_trace=tool_trace,
                analysis=freeform_analysis,
            )
            structured = self.structured_llm.invoke(structured_prompt)
        else:
            structured = self._invoke_groq_with_context_fallback(query=query, plan_text=plan_text, context=context)

        confidence = self._estimate_confidence(query)
        response = RiskAnalysisResponse(
            summary=structured.summary,
            risks=structured.risks,
            severity_score=structured.severity_score,
            recommendations=structured.recommendations,
            confidence_score=confidence,
        )
        eval_context = self._truncate_text(context, eval_context_limit)
        response.evaluation = self.evaluator.evaluate(query=query, context=eval_context, response=response)

        chat_history.append(HumanMessage(content=query))
        chat_history.append(AIMessage(content=json.dumps(response.model_dump())))

        logger.info("Completed analysis for session=%s", session_id)
        return response
