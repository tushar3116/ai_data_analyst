"""Comprehensive regression test suite for AI Data Analyst (no paid API calls)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from backend.app.main import app
from backend.app.schemas import ChatResponse, UploadResponse
from backend.app.state import clear_active_session, get_active_session
from modal.services.analyst_agent import ask_dataframe_question, normalize_agent_answer
from modal.services.csv_auditor import (
    LLMAuditIssue,
    LLMAuditReport,
    _compute_file_hash,
    _extract_json_from_response,
    _get_or_create_vector_store,
    _retrieve_rules_via_rag,
    audit_dataframe,
    run_deterministic_audit,
)
from modal.services.response_utils import extract_text_from_response


def _build_titanic_418_df() -> pd.DataFrame:
    """Create a 418-row, 12-column Titanic-shaped regression DataFrame."""
    rows = []
    for idx in range(1, 419):
        survived = 1 if idx <= 152 else 0
        pclass = (idx % 3) + 1
        sex = "female" if idx % 2 == 0 else "male"
        age = None if idx <= 86 else float(18 + (idx % 45))
        fare = None if idx == 1 else round(7.25 + (idx % 80) * 1.5 + (250.0 if idx > 400 else 0.0), 2)
        name = f"Passenger_{idx}"
        if idx == 10:
            name = "  Passenger_10"
        elif idx == 20:
            name = "Passenger_20  "
        cabin = f"C{idx}" if idx <= 91 else None  # 327 missing (~78.23%)
        embarked = None if idx == 5 else ["S", "C", "Q"][idx % 3]
        rows.append(
            {
                "PassengerId": idx,
                "Survived": survived,
                "Pclass": pclass,
                "Name": name,
                "Sex": sex,
                "Age": age,
                "SibSp": idx % 3,
                "Parch": idx % 2,
                "Ticket": f"TK-{1000 + idx}",
                "Fare": fare,
                "Cabin": cabin,
                "Embarked": embarked,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1 & 2. Gemini structured-output parsing & malformed response handling
# ---------------------------------------------------------------------------


def test_gemini_structured_output_via_with_structured_output():
    df = pd.DataFrame({"Age": [20.0, None, 30.0], "Sex": ["male", "female", "male"]})

    mock_report = LLMAuditReport(
        summary="Scanned 3 rows across 2 columns; found missing values in Age.",
        issues=[
            LLMAuditIssue(
                title="Missing values in Age",
                severity="high",
                column="Age",
                affected_count=999,  # Deliberately wrong to verify Pandas reconciliation
                missing_percentage=99.9,
                category="data_error",
                why_detected="Null value detected in Age.",
                description="Missing Age value found.",
                rule_applied="RULE-001",
                pandas_command="df['Age'] = df['Age'].fillna(df['Age'].median())",
            )
        ],
        full_cleaning_script="df['Age'] = df['Age'].fillna(df['Age'].median())",
    )

    class FakeStructuredRunnable:
        def invoke(self, _messages):
            return {"parsed": mock_report, "raw": AIMessage(content="ok"), "parsing_error": None}

    class FakeLLM:
        def with_structured_output(self, schema, method="json_schema", include_raw=True):
            return FakeStructuredRunnable()

    with (
        patch("modal.services.csv_auditor.is_api_key_configured", return_value=True),
        patch("modal.services.csv_auditor.get_llm", return_value=FakeLLM()),
        patch(
            "modal.services.csv_auditor._retrieve_rules_via_rag",
            return_value=([{"rule_id": "RULE-001", "title": "Numeric Missing", "content": "[RULE-001] ..."}], "chromadb"),
        ),
    ):
        result = audit_dataframe(df)

    assert result["ai_mode"] == "gemini_rag"
    assert result["warning"] is None
    age_issues = [i for i in result["issues"] if i["column"] == "Age" and "missing" in i["title"].lower()]
    assert len(age_issues) == 1
    # Pandas remains source of truth for exact missing count & percentage
    assert age_issues[0]["affected_count"] == 1
    assert age_issues[0]["missing_percentage"] == 33.33


def test_gemini_content_blocks_and_markdown_fence_json_extraction():
    payload = {
        "summary": "Dataset summary",
        "issues": [
            {
                "title": "Missing values in Age",
                "severity": "high",
                "category": "data_error",
                "column": "Age",
                "description": "1 missing value found",
                "rule_applied": "RULE-001",
                "pandas_command": "df['Age'] = df['Age'].fillna(df['Age'].median())",
            }
        ],
        "full_cleaning_script": "df['Age'] = df['Age'].fillna(df['Age'].median())",
    }
    fenced = f"Here is the audit:\n```json\n{json.dumps(payload)}\n```"
    ai_msg = AIMessage(content=[{"type": "thinking", "thinking": "checking"}, {"type": "text", "text": fenced}])

    parsed = _extract_json_from_response(ai_msg)
    assert parsed is not None
    assert parsed["summary"] == "Dataset summary"
    assert parsed["issues"][0]["column"] == "Age"


def test_gemini_malformed_response_triggers_retry_and_succeeds():
    df = pd.DataFrame({"Age": [20.0, None]})
    valid_json = json.dumps(
        {
            "summary": "Recovered audit summary",
            "issues": [
                {
                    "title": "Missing values in Age",
                    "severity": "high",
                    "category": "data_error",
                    "column": "Age",
                    "description": "1 missing value in Age.",
                    "rule_applied": "RULE-001",
                    "pandas_command": "df['Age'] = df['Age'].fillna(df['Age'].median())",
                }
            ],
            "full_cleaning_script": "df['Age'] = df['Age'].fillna(df['Age'].median())",
        }
    )

    class RetryFakeLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, _messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(content=[{"type": "text", "text": "NOT VALID JSON {{{oops"}])
            return AIMessage(content=[{"type": "text", "text": valid_json}])

    fake_llm = RetryFakeLLM()
    with (
        patch("modal.services.csv_auditor.is_api_key_configured", return_value=True),
        patch("modal.services.csv_auditor.get_llm", return_value=fake_llm),
        patch("modal.services.csv_auditor._retrieve_rules_via_rag", return_value=([], "keyword_fallback")),
    ):
        result = audit_dataframe(df)

    assert fake_llm.calls == 2
    assert result["ai_mode"] == "gemini_rag"
    assert result["summary"] == "Recovered audit summary"


def test_gemini_persistent_failure_falls_back_without_losing_findings():
    df = pd.DataFrame({"Age": [25.0, None], "Name": [" Alice ", "Bob"]})

    class BrokenLLM:
        def invoke(self, _messages):
            return AIMessage(content="Still broken non-json output")

    with (
        patch("modal.services.csv_auditor.is_api_key_configured", return_value=True),
        patch("modal.services.csv_auditor.get_llm", return_value=BrokenLLM()),
        patch("modal.services.csv_auditor._retrieve_rules_via_rag", return_value=([], "keyword_fallback")),
    ):
        result = audit_dataframe(df)

    assert result["ai_mode"] == "deterministic_fallback"
    assert result["warning"] is not None
    assert "Gemini AI audit failed" in result["warning"]
    cols = {i["column"] for i in result["issues"]}
    assert "Age" in cols
    assert "Name" in cols


# ---------------------------------------------------------------------------
# 3. Deterministic fallback when API key missing
# ---------------------------------------------------------------------------


def test_deterministic_fallback_when_api_key_missing():
    df = pd.DataFrame({"Score": [10, 20, None]})
    with patch("modal.services.csv_auditor.is_api_key_configured", return_value=False):
        result = audit_dataframe(df)

    assert result["ai_mode"] == "deterministic_fallback"
    assert "GOOGLE_API_KEY" in result["warning"]
    assert len(result["issues"]) >= 1


# ---------------------------------------------------------------------------
# 4 & 5. LangChain content-block & plain string answer normalization
# ---------------------------------------------------------------------------


def test_extract_text_from_gemini_content_blocks():
    blocks = [
        {"type": "thinking", "thinking": "internal reasoning"},
        {
            "type": "text",
            "text": "**152 passengers survived** out of 418 total passengers.\n\nThe survival rate was **36.36%**.",
            "extras": {"signature": "abc"},
        },
    ]
    assert (
        extract_text_from_response(blocks)
        == "**152 passengers survived** out of 418 total passengers.\n\nThe survival rate was **36.36%**."
    )
    assert extract_text_from_response(AIMessage(content=blocks)).startswith("**152 passengers survived**")
    # Already-stringified Python repr list from legacy code
    assert extract_text_from_response(str(blocks)).startswith("**152 passengers survived**")


def test_normalize_agent_answer_variants():
    assert normalize_agent_answer({"output": "Plain string answer"}) == "Plain string answer"
    assert (
        normalize_agent_answer(
            {"output": [{"type": "text", "text": "152 passengers survived."}]}
        )
        == "152 passengers survived."
    )
    assert normalize_agent_answer({"output": {"answer": "Nested dict answer"}}) == "Nested dict answer"
    assert "could not generate a readable answer" in normalize_agent_answer({"output": ""}).lower()
    assert "step limit" in normalize_agent_answer({"output": "Agent stopped due to iteration limit or time limit."}).lower()


# ---------------------------------------------------------------------------
# 6, 7, 8, 9, 10. Pandas calculations, missing, duplicates, column names, whitespace
# ---------------------------------------------------------------------------


def test_deterministic_pandas_checks():
    df = pd.DataFrame(
        {
            "Customer Name": [" Alice ", "Bob", "Bob", None],
            "Order$Amount": ["$100", "$200", "$200", "$300"],
            "Age": [25, -5, -5, 40],
        }
    )
    audit = run_deterministic_audit(df)

    assert audit["row_count"] == 4
    assert audit["column_count"] == 3
    assert audit["duplicate_rows"] == 1
    assert audit["missing_counts"]["Customer Name"] == 1
    assert audit["whitespace_issues"]["Customer Name"] == 1
    assert "Customer Name" in audit["messy_column_names"]
    assert "Order$Amount" in audit["messy_column_names"]
    assert "Order$Amount" in audit["numeric_as_string_columns"]
    assert audit["invalid_negative_columns"]["Age"] == 2
    assert audit["numeric_summary"]["Age"]["median"] == 10.0


# ---------------------------------------------------------------------------
# 11. Titanic dataset audit regression test (418 rows, 12 columns)
# ---------------------------------------------------------------------------


def test_titanic_418_audit_regression():
    df = _build_titanic_418_df()
    assert df.shape == (418, 12)

    with patch("modal.services.csv_auditor.is_api_key_configured", return_value=False):
        result = audit_dataframe(df)

    stats = result["audit_stats"]
    assert stats["row_count"] == 418
    assert stats["column_count"] == 12
    assert stats["missing_counts"]["Age"] == 86
    assert stats["missing_counts"]["Fare"] == 1
    assert stats["missing_counts"]["Embarked"] == 1
    assert stats["missing_counts"]["Cabin"] == 327
    assert stats["missing_percentages"]["Cabin"] == 78.23
    assert stats["whitespace_issues"]["Name"] == 2
    assert stats["invalid_negative_columns"] == {}

    # PassengerId uniqueness & Survived binary check
    id_checks = {c["column"]: c for c in stats["identifier_checks"]}
    assert id_checks["PassengerId"]["is_unique"] is True

    bin_checks = {c["column"]: c for c in stats["binary_checks"]}
    assert bin_checks["Survived"]["is_valid_binary"] is True
    assert bin_checks["Survived"]["distinct_values"] == [0, 1]

    # Pclass and Embarked profiled cleanly without being marked broken
    cat_cols = {c["column"]: c for c in stats["categorical_profiles"]}
    assert "Pclass" in cat_cols
    assert "Embarked" in cat_cols

    # Verify dataset characteristic vs data_error classification
    issues_by_col = {}
    for issue in result["issues"]:
        issues_by_col.setdefault(issue["column"], []).append(issue)

    assert any(i["category"] == "data_error" and i["affected_count"] == 86 for i in issues_by_col["Age"])
    assert any(i["category"] == "data_error" and i["affected_count"] == 1 for i in issues_by_col["Fare"])
    assert any(i["category"] == "data_error" and i["affected_count"] == 2 for i in issues_by_col["Name"])
    assert any(i["category"] == "dataset_characteristic" and i["severity"] == "info" for i in issues_by_col["PassengerId"])
    assert any(i["category"] == "dataset_characteristic" and i["severity"] == "info" for i in issues_by_col["Survived"])
    assert any(i["missing_percentage"] == 78.23 and i["rule_applied"] == "RULE-012" for i in issues_by_col["Cabin"])

    # Clean dataset should not return unrelated rules (e.g. RULE-005 dates shouldn't trigger)
    rule_ids = {r["rule_id"] for r in result["retrieved_rules"]}
    assert "RULE-001" in rule_ids
    assert "RULE-006" in rule_ids
    assert "RULE-005" not in rule_ids


def test_chromadb_refreshes_when_rule_text_changes_with_same_rule_count(tmp_path: Path):
    rules_file = tmp_path / "rules.txt"
    persist_dir = tmp_path / "chroma"
    rules_file.write_text("[RULE-001] Alpha\nOld rule text\n\n[RULE-002] Beta\nSecond text", encoding="utf-8")

    class FakeCollection:
        def __init__(self):
            self.docs = {}

        def count(self):
            return len(self.docs)

        def get(self):
            return {"ids": list(self.docs.keys())}

        def delete(self, ids):
            for rid in ids:
                self.docs.pop(rid, None)

    class FakeChroma:
        shared_store = {}

        def __init__(self, collection_name, embedding_function, persist_directory):
            self._collection = FakeCollection()
            self._collection.docs = FakeChroma.shared_store

        def add_documents(self, documents, ids):
            for doc, rid in zip(documents, ids):
                self._collection.docs[rid] = doc.page_content

    with (
        patch("modal.services.csv_auditor.get_embeddings", return_value=object()),
        patch("modal.services.csv_auditor.Chroma", FakeChroma),
    ):
        _get_or_create_vector_store(rules_file, persist_dir)
        assert FakeChroma.shared_store["RULE-001"].endswith("Old rule text")

        # Edit rule text WITHOUT changing rule count (still 2 rules)
        rules_file.write_text("[RULE-001] Alpha\nUpdated rule text\n\n[RULE-002] Beta\nSecond text", encoding="utf-8")
        _get_or_create_vector_store(rules_file, persist_dir)
        assert FakeChroma.shared_store["RULE-001"].endswith("Updated rule text")


# ---------------------------------------------------------------------------
# 12. API response validation & original DataFrame preservation
# ---------------------------------------------------------------------------


def test_api_upload_and_chat_response_validation():
    clear_active_session()
    client = TestClient(app)

    titanic_df = _build_titanic_418_df()
    csv_bytes = titanic_df.to_csv(index=False).encode("utf-8")

    with patch("modal.services.csv_auditor.is_api_key_configured", return_value=False):
        res_upload = client.post(
            "/upload",
            files={"file": ("tested.csv", io.BytesIO(csv_bytes), "text/csv")},
        )

    assert res_upload.status_code == 200, res_upload.text
    validated_upload = UploadResponse.model_validate(res_upload.json())
    assert validated_upload.filename == "tested.csv"
    assert validated_upload.row_count == 418
    assert validated_upload.column_count == 12

    # Mock LangChain Pandas agent returning Gemini list-of-dicts content blocks
    fake_agent_result = {
        "output": [
            {
                "type": "text",
                "text": "**152 passengers survived** out of 418 total passengers.\n\nThe survival rate was **36.36%**.",
            }
        ],
        "intermediate_steps": [
            (SimpleNamespace(tool_input={"query": "df[df['Survived'] == 1].shape[0]"}), "152")
        ],
    }

    class FakeAgentExecutor:
        def invoke(self, _payload):
            return fake_agent_result

    with (
        patch("modal.services.analyst_agent.require_google_api_key", return_value="fake-key"),
        patch("modal.services.analyst_agent.get_llm", return_value=object()),
        patch("modal.services.analyst_agent.create_pandas_dataframe_agent", return_value=FakeAgentExecutor()),
    ):
        res_chat = client.post("/chat", json={"question": "How many people survived?"})

    assert res_chat.status_code == 200, res_chat.text
    validated_chat = ChatResponse.model_validate(res_chat.json())
    assert validated_chat.filename == "tested.csv"
    assert validated_chat.answer.startswith("**152 passengers survived**")
    assert "{'type': 'text'" not in validated_chat.answer
    assert validated_chat.executed_code == ["df[df['Survived'] == 1].shape[0]"]

    # Confirm original DataFrame in session state was preserved unchanged
    session = get_active_session()
    assert session is not None
    assert session.df.shape == (418, 12)
    assert int(session.df["Age"].isna().sum()) == 86
