"""Conversational Pandas DataFrame Q&A agent powered by LangChain and Gemini."""

from __future__ import annotations

from typing import Any

import pandas as pd
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent

from modal.services.llm_provider import get_llm, require_google_api_key

ANALYST_PREFIX = (
    "You are an expert data analyst working with a Pandas DataFrame named `df`. "
    "Always inspect and compute answers directly from `df` using the Python REPL tool—"
    "never guess or fabricate numbers. "
    "Handle missing values (`NaN`), string whitespace, and type conversions safely when needed "
    "without mutating `df` permanently unless asked to inspect cleaned results on a copy. "
    "Respond clearly like a data analyst: state the exact computed numbers, breakdowns, "
    "and brief analytical takeaways."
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
            snippets.append(str(tool_input["query"]))
        elif isinstance(tool_input, str) and tool_input.strip():
            snippets.append(tool_input.strip())
    return snippets


def ask_dataframe_question(
    df: pd.DataFrame,
    question: str,
    verbose: bool = True,
) -> dict[str, Any]:
    """Answer a natural-language question against the active DataFrame."""
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("Question cannot be empty.")

    require_google_api_key()
    llm = get_llm(temperature=0.0)

    # Check if tabulate is available for markdown DataFrame previews in the prompt
    try:
        import tabulate  # noqa: F401
        include_df = True
    except ImportError:
        include_df = False

    agent = create_pandas_dataframe_agent(
        llm=llm,
        df=df,
        agent_type="tool-calling",
        prefix=ANALYST_PREFIX,
        verbose=verbose,
        return_intermediate_steps=True,
        max_iterations=12,
        include_df_in_prompt=include_df,
        allow_dangerous_code=True,
        agent_executor_kwargs={"handle_parsing_errors": True},
    )

    result = agent.invoke({"input": clean_question})
    answer = result.get("output", "")
    if not isinstance(answer, str):
        answer = str(answer)

    executed_code = _extract_executed_code(result.get("intermediate_steps", []))
    return {
        "answer": answer.strip(),
        "executed_code": executed_code,
    }
