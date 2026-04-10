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
        if provider == "openai":
            self.llm = ChatOpenAI(
                model=model_name,
                openai_api_key=api_key,
                temperature=0.2,
            )
        elif provider == "gemini":
            self.llm = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                temperature=0.2,
            )
        else:
            raise ValueError("Unsupported provider. Use 'openai' or 'gemini'.")

        self.rag_service = rag_service
        self.session_history: Dict[str, List[BaseMessage]] = defaultdict(list)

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

    def analyze(self, query: str, session_id: str = "default") -> RiskAnalysisResponse:
        chat_history = self.session_history[session_id]
        context = self.rag_service.get_relevant_context(query, k=4)

        plan_prompt = PLANNING_PROMPT.format(query=query, context=context)
        try:
            reasoning_plan = self.plan_llm.invoke(plan_prompt)
            plan_text = "\n".join([f"{idx + 1}. {step}" for idx, step in enumerate(reasoning_plan.steps)])
        except Exception:
            logger.exception("Planning step failed, using fallback plan")
            plan_text = "1. Retrieve evidence\n2. Quantify risk\n3. Synthesize implications\n4. Recommend actions"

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

        confidence = self._estimate_confidence(query)
        response = RiskAnalysisResponse(
            summary=structured.summary,
            risks=structured.risks,
            severity_score=structured.severity_score,
            recommendations=structured.recommendations,
            confidence_score=confidence,
        )
        response.evaluation = self.evaluator.evaluate(query=query, context=context, response=response)

        chat_history.append(HumanMessage(content=query))
        chat_history.append(AIMessage(content=json.dumps(response.model_dump())))

        logger.info("Completed analysis for session=%s", session_id)
        return response
