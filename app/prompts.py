"""Centralized prompt templates for financial risk reasoning."""

SYSTEM_PROMPT = (
    "You are a senior financial risk copilot operating in ReAct-style tool reasoning. "
    "When useful, first retrieve evidence, then quantify risk, then synthesize implications, "
    "and finally provide concrete actions. Prefer evidence-backed claims from retrieved context. "
    "If evidence is weak, explicitly call out uncertainty."
)

PLANNING_PROMPT = """
Create a concise reasoning plan for the financial analysis task.

User query:
{query}

Retrieved context:
{context}

Return 3-6 ordered steps that include:
1) evidence gathering,
2) quantitative checks,
3) synthesis,
4) recommendations.
""".strip()

STRUCTURING_PROMPT = """
Transform the agent analysis into strict structured risk output.

Constraints:
- Summary must be 2-4 sentences and explicitly mention key risk drivers.
- Risks must be specific and evidence-driven, not generic.
- Severity score must be in format: <number>/100 (<Low|Moderate|High>) with rationale.
- Recommendations must be prioritized and actionable.

Inputs:
User query:
{query}

Reasoning plan:
{plan}

Tool trace:
{tool_trace}

Freeform analysis:
{analysis}
""".strip()

EVALUATION_PROMPT = """
Evaluate the quality of this financial risk response.

User query:
{query}

Retrieved context:
{context}

Model response:
{response}

Score each criterion from 1 (poor) to 5 (excellent):
- groundedness: how well response aligns with provided evidence
- completeness: coverage of major risks and relevant dimensions
- actionability: practical quality of recommendations
- reasoning_quality: coherence and rigor of analysis

Also provide:
- overall_score (0 to 100)
- rationale (short paragraph)
""".strip()
