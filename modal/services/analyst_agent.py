"""Conversational Pandas DataFrame Q&A agent powered by LangChain and Gemini."""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent

from modal.services.llm_provider import get_llm, require_google_api_key
from modal.services.response_utils import extract_text_from_response

ANALYST_PREFIX = (
    "You are an expert data analyst working with a Pandas DataFrame named `df`. "
    "Always inspect and compute answers directly from `df` using the Python REPL tool — "
    "never guess or fabricate numbers. "
    "Handle missing values (`NaN`), string whitespace, and type conversions safely without "
    "permanently altering the source dataset. "
    "If a question asks about columns or fields not present in `df`, clearly explain that they do "
    "not exist and list the available columns. "
    "Remember that values and labels reflect only what is recorded in the uploaded CSV file. "
    "Respond in clear, conversational Markdown with exact computed counts, percentages, and brief takeaways."
)


def _extract_executed_code(intermediate_steps: list[Any]) -> list[str]:
    """Extract Python snippets executed by the agent from intermediate steps."""
    snippets: list[str] = []
    for step in intermediate_steps or []:
        if not isinstance(step, (tuple, list)) or len(step) < 1:
            continue
        action = step[0]
        tool_input = getattr(action, "tool_input", None)
        if isinstance(tool_input, dict) and "query" in tool_input:
            code = str(tool_input["query"]).strip()
            if code:
                snippets.append(code)
        elif isinstance(tool_input, str) and tool_input.strip():
            snippets.append(tool_input.strip())
    return snippets


def normalize_agent_answer(result: Any) -> str:
    """Normalize LangChain AgentExecutor or LLM output into clean conversational text."""
    if isinstance(result, dict):
        raw_output = result.get("output")
        answer = extract_text_from_response(raw_output)
        if not answer and result.get("messages"):
            answer = extract_text_from_response(result["messages"][-1])
    else:
        answer = extract_text_from_response(result)

    if not answer:
        return (
            "I could not generate a readable answer from the dataset for that question. "
            "Please try rephrasing or ask about specific columns in your CSV."
        )

    if answer.startswith("Agent stopped due to iteration limit"):
        return (
            "The analysis reached the step limit before producing a final summary. "
            "Try asking a more specific question about your columns."
        )

    return answer


def _build_question_with_history(
    question: str,
    history: Optional[list[dict[str, str]]] = None,
) -> str:
    """Attach recent conversation turns so follow-up questions resolve cleanly."""
    if not history:
        return question

    recent = [
        turn
        for turn in history[-6:]
        if isinstance(turn, dict) and turn.get("role") in {"user", "assistant"} and turn.get("content")
    ]
    if not recent:
        return question

    context_lines = ["Recent conversation context (for resolving follow-up questions):"]
    for turn in recent:
        speaker = "User" if turn["role"] == "user" else "Analyst"
        content = extract_text_from_response(turn["content"])
        if content:
            context_lines.append(f"{speaker}: {content[:500]}")
    context_lines.append(f"\nCurrent question: {question}")
    return "\n".join(context_lines)


def ask_dataframe_question(
    df: pd.DataFrame,
    question: str,
    history: Optional[list[dict[str, str]]] = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Answer a natural-language question against a protected copy of the active DataFrame."""
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("Question cannot be empty.")

    require_google_api_key()
    llm = get_llm(temperature=0.0)

    # Work on a copy so user queries can never mutate the stored dataset
    working_df = df.copy()

    # Check if tabulate is available for markdown DataFrame previews in the prompt
    try:
        import tabulate  # noqa: F401
        include_df = True
    except ImportError:
        include_df = False

    agent = create_pandas_dataframe_agent(
        llm=llm,
        df=working_df,
        agent_type="tool-calling",
        prefix=ANALYST_PREFIX,
        verbose=verbose,
        return_intermediate_steps=True,
        max_iterations=12,
        include_df_in_prompt=include_df,
        allow_dangerous_code=True,
        agent_executor_kwargs={"handle_parsing_errors": True},
    )

    prompt_input = _build_question_with_history(clean_question, history=history)
    result = agent.invoke({"input": prompt_input})

    answer = normalize_agent_answer(result)
    executed_code = _extract_executed_code(
        result.get("intermediate_steps", []) if isinstance(result, dict) else []
    )
    return {
        "answer": answer,
        "executed_code": executed_code,
    }
