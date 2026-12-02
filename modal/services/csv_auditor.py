"""CSV auditor: deterministic Pandas checks, ChromaDB RAG rule lookup, and LLM fix generation."""

from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from modal.services.llm_provider import (
    get_chroma_persist_dir,
    get_cleaning_rules_path,
    get_embeddings,
    get_llm,
    is_api_key_configured,
)


def _safe_float(value: Any) -> Optional[float]:
    """Convert numpy/pandas numeric values to JSON-safe Python floats."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, 4)


def _load_rule_documents(rules_path: Path) -> list[Document]:
    """Parse cleaning_rules.txt into one LangChain Document per rule block."""
    if not rules_path.exists():
        return []
    raw_text = rules_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    blocks = [block.strip() for block in re.split(r"\n\s*\n", raw_text) if block.strip()]
    docs: list[Document] = []
    for idx, block in enumerate(blocks):
        first_line = block.splitlines()[0]
        match = re.match(r"\[(RULE-\d+)\]\s*(.*)", first_line)
        rule_id = match.group(1) if match else f"RULE-{idx + 1:03d}"
        title = match.group(2).strip() if match else first_line[:80]
        docs.append(
            Document(
                page_content=block,
                metadata={"rule_id": rule_id, "title": title, "source": str(rules_path.name)},
            )
        )
    return docs


def _get_or_create_vector_store(rules_path: Path, persist_dir: Path) -> Chroma:
    """Load or build the persisted ChromaDB collection for cleaning rules."""
    persist_dir.mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings()
    docs = _load_rule_documents(rules_path)

    vector_store = Chroma(
        collection_name="cleaning_rules",
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )

    existing_count = vector_store._collection.count()
    if docs and existing_count != len(docs):
        # Reset collection cleanly if rules file is new or updated
        if existing_count > 0:
            existing_ids = vector_store._collection.get().get("ids", [])
            if existing_ids:
                vector_store._collection.delete(ids=existing_ids)
        ids = [doc.metadata["rule_id"] for doc in docs]
        vector_store.add_documents(documents=docs, ids=ids)

    return vector_store


def run_deterministic_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Run deterministic Pandas quality checks on a DataFrame."""
    row_count = int(len(df))
    col_count = int(len(df.columns))

    dtypes = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
    missing_counts = {str(col): int(df[col].isna().sum()) for col in df.columns}
    missing_percentages = {
        str(col): round((cnt / row_count) * 100, 2) if row_count > 0 else 0.0
        for col, cnt in missing_counts.items()
    }
    unique_counts = {str(col): int(df[col].nunique(dropna=True)) for col in df.columns}

    duplicate_rows = int(df.duplicated().sum())
    empty_rows = int(df.isna().all(axis=1).sum())
    empty_columns = [str(col) for col in df.columns if df[col].isna().all()]
    constant_columns = [
        str(col)
        for col in df.columns
        if col not in empty_columns and int(df[col].nunique(dropna=False)) <= 1
    ]

    messy_column_names = [
        str(col)
        for col in df.columns
        if str(col) != re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")
    ]

    whitespace_issues: dict[str, int] = {}
    inconsistent_casing_columns: list[str] = []
    numeric_as_string_columns: list[str] = []
    date_as_string_columns: list[str] = []

    for col in df.columns:
        col_name = str(col)
        series = df[col]
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            non_null = series.dropna().astype(str)
            if non_null.empty:
                continue

            ws_count = int((non_null != non_null.str.strip()).sum())
            if ws_count > 0:
                whitespace_issues[col_name] = ws_count

            stripped = non_null.str.strip()
            if stripped.nunique() > stripped.str.lower().nunique():
                inconsistent_casing_columns.append(col_name)

            # Check if object column actually holds numbers like "$1,250.00" or "45%"
            cleaned_num = stripped.str.replace(r"[$,%\s,]", "", regex=True)
            parsed_num = pd.to_numeric(cleaned_num, errors="coerce")
            num_ratio = float(parsed_num.notna().mean())
            if num_ratio >= 0.8:
                numeric_as_string_columns.append(col_name)
                continue

            # Check if object column holds date strings
            sample = stripped.head(50)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                parsed_dates = pd.to_datetime(sample, errors="coerce")
            if float(parsed_dates.notna().mean()) >= 0.8:
                date_as_string_columns.append(col_name)

    numeric_summary: dict[str, dict[str, Any]] = {}
    outlier_columns: dict[str, int] = {}
    negative_value_columns: dict[str, int] = {}

    for col in df.select_dtypes(include=["number"]).columns:
        col_name = str(col)
        series = df[col].dropna()
        if series.empty:
            numeric_summary[col_name] = {"count": 0}
            continue

        q25 = _safe_float(series.quantile(0.25))
        q75 = _safe_float(series.quantile(0.75))
        iqr_outliers = 0
        if q25 is not None and q75 is not None:
            iqr = q75 - q25
            if iqr > 0:
                lower = q25 - 1.5 * iqr
                upper = q75 + 1.5 * iqr
                iqr_outliers = int(((series < lower) | (series > upper)).sum())
        if iqr_outliers > 0:
            outlier_columns[col_name] = iqr_outliers

        neg_count = int((series < 0).sum())
        if neg_count > 0:
            negative_value_columns[col_name] = neg_count

        numeric_summary[col_name] = {
            "count": int(series.count()),
            "mean": _safe_float(series.mean()),
            "std": _safe_float(series.std()),
            "min": _safe_float(series.min()),
            "q25": q25,
            "median": _safe_float(series.median()),
            "q75": q75,
            "max": _safe_float(series.max()),
            "iqr_outliers": iqr_outliers,
            "negative_count": neg_count,
        }

    return {
        "row_count": row_count,
        "column_count": col_count,
        "columns": [str(c) for c in df.columns],
        "dtypes": dtypes,
        "missing_counts": missing_counts,
        "missing_percentages": missing_percentages,
        "unique_counts": unique_counts,
        "duplicate_rows": duplicate_rows,
        "empty_rows": empty_rows,
        "empty_columns": empty_columns,
        "constant_columns": constant_columns,
        "messy_column_names": messy_column_names,
        "whitespace_issues": whitespace_issues,
        "inconsistent_casing_columns": inconsistent_casing_columns,
        "numeric_as_string_columns": numeric_as_string_columns,
        "date_as_string_columns": date_as_string_columns,
        "outlier_columns": outlier_columns,
        "negative_value_columns": negative_value_columns,
        "numeric_summary": numeric_summary,
    }


def _build_rag_query(audit: dict[str, Any]) -> str:
    """Create a descriptive RAG query based on detected deterministic issues."""
    topics: list[str] = []
    if any(cnt > 0 for cnt in audit["missing_counts"].values()):
        topics.append("missing values imputation numeric categorical dropna")
    if audit["duplicate_rows"] > 0:
        topics.append("duplicate rows primary keys drop_duplicates")
    if audit["numeric_as_string_columns"]:
        topics.append("numeric stored as string currency symbols to_numeric")
    if audit["date_as_string_columns"]:
        topics.append("dates stored as string object to_datetime")
    if audit["whitespace_issues"] or audit["inconsistent_casing_columns"]:
        topics.append("leading trailing whitespace inconsistent string casing")
    if audit["constant_columns"]:
        topics.append("constant zero variance columns")
    if audit["outlier_columns"] or audit["negative_value_columns"]:
        topics.append("outliers negative impossible values IQR clipping")
    if audit["messy_column_names"]:
        topics.append("messy non-standard column names snake_case")
    if audit["empty_rows"] > 0 or audit["empty_columns"]:
        topics.append("empty rows empty columns dropna all")

    if not topics:
        topics.append("general csv data quality validation summary checks")

    return "; ".join(topics)


def _retrieve_rules_via_rag(
    audit: dict[str, Any], rules_path: Path, persist_dir: Path, k: int = 5
) -> tuple[list[dict[str, str]], str]:
    """Retrieve relevant cleaning rules using ChromaDB, with local keyword fallback."""
    query = _build_rag_query(audit)
    all_docs = _load_rule_documents(rules_path)

    if is_api_key_configured():
        try:
            vector_store = _get_or_create_vector_store(rules_path, persist_dir)
            matched_docs = vector_store.similarity_search(query, k=min(k, max(len(all_docs), 1)))
            rules = [
                {
                    "rule_id": doc.metadata.get("rule_id", "RULE"),
                    "title": doc.metadata.get("title", "Cleaning Rule"),
                    "content": doc.page_content,
                }
                for doc in matched_docs
            ]
            return rules, "chromadb"
        except Exception:
            pass

    # Local keyword fallback when API key isn't configured or Chroma embedding fails
    query_terms = set(re.findall(r"[a-z0-9_]+", query.lower()))
    scored: list[tuple[int, Document]] = []
    for doc in all_docs:
        doc_terms = set(re.findall(r"[a-z0-9_]+", doc.page_content.lower()))
        score = len(query_terms & doc_terms)
        scored.append((score, doc))
    scored.sort(key=lambda item: item[0], reverse=True)
    top_docs = [doc for _, doc in scored[:k]]
    rules = [
        {
            "rule_id": doc.metadata.get("rule_id", "RULE"),
            "title": doc.metadata.get("title", "Cleaning Rule"),
            "content": doc.page_content,
        }
        for doc in top_docs
    ]
    return rules, "keyword_fallback"


def _build_deterministic_issues(audit: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    """Build plain-English issues and exact Pandas fix commands without an LLM call."""
    issues: list[dict[str, Any]] = []
    script_lines: list[str] = ["import pandas as pd", ""]

    if audit["empty_rows"] > 0 or audit["empty_columns"]:
        cmd = "df = df.dropna(how='all').dropna(axis=1, how='all')"
        issues.append(
            {
                "title": "Completely Empty Rows or Columns",
                "severity": "medium",
                "column": ", ".join(audit["empty_columns"]) if audit["empty_columns"] else None,
                "description": (
                    f"Found {audit['empty_rows']} completely empty row(s) and "
                    f"{len(audit['empty_columns'])} completely empty column(s)."
                ),
                "rule_applied": "RULE-010",
                "pandas_command": cmd,
            }
        )
        script_lines.append(cmd)

    if audit["messy_column_names"]:
        cmd = (
            "df.columns = df.columns.str.strip().str.lower()"
            ".str.replace(r'[^a-z0-9]+', '_', regex=True).str.strip('_')"
        )
        issues.append(
            {
                "title": "Non-Standard Column Names",
                "severity": "low",
                "column": ", ".join(audit["messy_column_names"]),
                "description": (
                    f"Columns {audit['messy_column_names']} contain spaces, uppercase letters, "
                    "or special characters."
                ),
                "rule_applied": "RULE-009",
                "pandas_command": cmd,
            }
        )
        script_lines.append(cmd)

    if audit["duplicate_rows"] > 0:
        cmd = "df = df.drop_duplicates().reset_index(drop=True)"
        issues.append(
            {
                "title": "Duplicate Rows Detected",
                "severity": "high",
                "column": None,
                "description": f"Found {audit['duplicate_rows']} exact duplicate row(s) in the dataset.",
                "rule_applied": "RULE-003",
                "pandas_command": cmd,
            }
        )
        script_lines.append(cmd)

    for col in audit["numeric_as_string_columns"]:
        cmd = (
            f"df[{col!r}] = pd.to_numeric("
            f"df[{col!r}].astype(str).str.replace(r'[$,%\\s,]', '', regex=True), errors='coerce')"
        )
        issues.append(
            {
                "title": f"Numeric Values Stored as Text in '{col}'",
                "severity": "high",
                "column": col,
                "description": (
                    f"Column '{col}' has dtype '{audit['dtypes'].get(col)}' but appears to contain "
                    "formatted numeric values (e.g., currency symbols, commas, or percentages)."
                ),
                "rule_applied": "RULE-004",
                "pandas_command": cmd,
            }
        )
        script_lines.append(cmd)

    for col in audit["date_as_string_columns"]:
        cmd = f"df[{col!r}] = pd.to_datetime(df[{col!r}], errors='coerce')"
        issues.append(
            {
                "title": f"Dates Stored as Text in '{col}'",
                "severity": "medium",
                "column": col,
                "description": f"Column '{col}' appears to store dates as strings instead of datetime.",
                "rule_applied": "RULE-005",
                "pandas_command": cmd,
            }
        )
        script_lines.append(cmd)

    for col, ws_count in audit["whitespace_issues"].items():
        if col in audit["inconsistent_casing_columns"]:
            cmd = f"df[{col!r}] = df[{col!r}].astype(str).str.strip().str.title()"
        else:
            cmd = f"df[{col!r}] = df[{col!r}].where(df[{col!r}].isna(), df[{col!r}].astype(str).str.strip())"
        issues.append(
            {
                "title": f"Whitespace / Casing Issues in '{col}'",
                "severity": "low",
                "column": col,
                "description": f"Column '{col}' has {ws_count} value(s) with leading/trailing whitespace.",
                "rule_applied": "RULE-006",
                "pandas_command": cmd,
            }
        )
        script_lines.append(cmd)

    for col in audit["inconsistent_casing_columns"]:
        if col in audit["whitespace_issues"]:
            continue
        cmd = f"df[{col!r}] = df[{col!r}].where(df[{col!r}].isna(), df[{col!r}].astype(str).str.strip().str.title())"
        issues.append(
            {
                "title": f"Inconsistent String Casing in '{col}'",
                "severity": "low",
                "column": col,
                "description": f"Column '{col}' contains mixed casing for equivalent string values.",
                "rule_applied": "RULE-006",
                "pandas_command": cmd,
            }
        )
        script_lines.append(cmd)

    for col, missing_cnt in audit["missing_counts"].items():
        if missing_cnt == 0 or col in audit["empty_columns"]:
            continue
        pct = audit["missing_percentages"].get(col, 0.0)
        is_numeric = col in df.select_dtypes(include=["number"]).columns
        if pct > 50.0:
            cmd = f"df = df.drop(columns=[{col!r}])"
            rule = "RULE-001" if is_numeric else "RULE-002"
        elif is_numeric:
            cmd = f"df[{col!r}] = df[{col!r}].fillna(df[{col!r}].median())"
            rule = "RULE-001"
        else:
            cmd = f"df[{col!r}] = df[{col!r}].fillna('Unknown')"
            rule = "RULE-002"

        issues.append(
            {
                "title": f"Missing Values in '{col}'",
                "severity": "high" if pct >= 20 else "medium",
                "column": col,
                "description": f"Column '{col}' is missing {missing_cnt} value(s) ({pct}% of rows).",
                "rule_applied": rule,
                "pandas_command": cmd,
            }
        )
        script_lines.append(cmd)

    for col in audit["constant_columns"]:
        cmd = f"df = df.drop(columns=[{col!r}])"
        issues.append(
            {
                "title": f"Zero-Variance Constant Column '{col}'",
                "severity": "low",
                "column": col,
                "description": f"Column '{col}' has only one unique value across the dataset.",
                "rule_applied": "RULE-007",
                "pandas_command": cmd,
            }
        )
        script_lines.append(cmd)

    for col, outlier_cnt in audit["outlier_columns"].items():
        stats = audit["numeric_summary"].get(col, {})
        q25 = stats.get("q25")
        q75 = stats.get("q75")
        cmd = (
            f"q1, q3 = df[{col!r}].quantile([0.25, 0.75]); iqr = q3 - q1; "
            f"df[{col!r}] = df[{col!r}].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)"
        )
        issues.append(
            {
                "title": f"Statistical Outliers in '{col}'",
                "severity": "medium",
                "column": col,
                "description": (
                    f"Column '{col}' has {outlier_cnt} value(s) outside the 1.5×IQR range "
                    f"(Q1={q25}, Q3={q75})."
                ),
                "rule_applied": "RULE-008",
                "pandas_command": cmd,
            }
        )
        script_lines.append(cmd)

    for col, neg_cnt in audit["negative_value_columns"].items():
        cmd = f"df = df[df[{col!r}].isna() | (df[{col!r}] >= 0)]"
        issues.append(
            {
                "title": f"Negative Values in '{col}'",
                "severity": "medium",
                "column": col,
                "description": (
                    f"Column '{col}' contains {neg_cnt} negative value(s); verify whether negatives "
                    "are valid or data entry errors."
                ),
                "rule_applied": "RULE-008",
                "pandas_command": cmd,
            }
        )
        script_lines.append(cmd)

    if not issues:
        summary = (
            f"Scanned {audit['row_count']} rows across {audit['column_count']} columns. "
            "No missing values, duplicate rows, or formatting anomalies were detected."
        )
        full_script = "# No cleaning actions required — dataset passed deterministic checks."
    else:
        summary = (
            f"Scanned {audit['row_count']} rows across {audit['column_count']} columns and "
            f"detected {len(issues)} data quality issue(s) requiring attention."
        )
        full_script = "\n".join(script_lines)

    return {
        "summary": summary,
        "issues": issues,
        "full_cleaning_script": full_script,
    }


def _extract_json_from_response(text: str) -> Optional[dict[str, Any]]:
    """Extract a JSON object from an LLM response string."""
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _generate_llm_report(
    audit: dict[str, Any],
    retrieved_rules: list[dict[str, str]],
    sample_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Use Gemini LLM + retrieved RAG rules to explain errors and generate exact Pandas fixes."""
    llm = get_llm(temperature=0.1)

    rules_text = "\n\n".join(rule["content"] for rule in retrieved_rules)
    system_prompt = (
        "You are a senior data engineer and CSV auditor. "
        "Given deterministic Pandas audit findings, sample rows, and retrieved cleaning rules, "
        "identify every data quality issue in plain English and provide exact, runnable Python/Pandas "
        "commands referencing the DataFrame variable `df`.\n\n"
        "Respond ONLY with valid JSON matching this schema:\n"
        "{\n"
        '  "summary": "2-3 sentence executive summary of dataset health",\n'
        '  "issues": [\n'
        "    {\n"
        '      "title": "Short issue title",\n'
        '      "severity": "high" | "medium" | "low",\n'
        '      "column": "column_name or null",\n'
        '      "description": "Plain-English explanation with exact counts/details",\n'
        '      "rule_applied": "RULE-XXX",\n'
        '      "pandas_command": "Exact single or multi-line Python/Pandas code using df"\n'
        "    }\n"
        "  ],\n"
        '  "full_cleaning_script": "Complete Python/Pandas script combining all recommended fixes"\n'
        "}"
    )

    user_prompt = (
        f"### Deterministic Audit Summary\n{json.dumps(audit, indent=2)}\n\n"
        f"### Sample Rows (first 5)\n{json.dumps(sample_rows, indent=2, default=str)}\n\n"
        f"### Retrieved Cleaning Rules (RAG)\n{rules_text}"
    )

    response = llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )
    content = response.content if isinstance(response.content, str) else str(response.content)
    parsed = _extract_json_from_response(content)
    if not parsed or "issues" not in parsed:
        raise ValueError("LLM response did not contain valid structured audit JSON.")
    return parsed


def _format_markdown_report(
    summary: str, issues: list[dict[str, Any]], full_script: str
) -> str:
    """Render a clean Markdown report from structured audit results."""
    lines = ["## Audit Summary", summary, ""]
    if not issues:
        lines.append("No data errors detected.")
    else:
        lines.append("## Detected Issues & Pandas Fixes")
        for idx, issue in enumerate(issues, start=1):
            col_label = f" (`{issue['column']}`)" if issue.get("column") else ""
            rule_label = f" [{issue['rule_applied']}]" if issue.get("rule_applied") else ""
            lines.append(
                f"### {idx}. {issue.get('title', 'Issue')}{col_label} — "
                f"{str(issue.get('severity', 'medium')).upper()}{rule_label}"
            )
            lines.append(issue.get("description", ""))
            cmd = issue.get("pandas_command", "")
            if cmd:
                lines.append(f"```python\n{cmd}\n```")
            lines.append("")

    if full_script:
        lines.extend(["## Combined Cleaning Script", f"```python\n{full_script}\n```"])
    return "\n".join(lines).strip()


def audit_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Run full CSV audit: deterministic Pandas scan + RAG rule lookup + LLM fix report."""
    audit_stats = run_deterministic_audit(df)
    rules_path = get_cleaning_rules_path()
    persist_dir = get_chroma_persist_dir()

    retrieved_rules, retrieval_mode = _retrieve_rules_via_rag(
        audit_stats, rules_path=rules_path, persist_dir=persist_dir
    )

    sample_rows = df.head(5).where(pd.notna(df.head(5)), None).to_dict(orient="records")

    ai_mode = "gemini_rag"
    warning: Optional[str] = None
    report_data: Optional[dict[str, Any]] = None

    if is_api_key_configured():
        try:
            report_data = _generate_llm_report(
                audit=audit_stats,
                retrieved_rules=retrieved_rules,
                sample_rows=sample_rows,
            )
        except Exception as exc:
            ai_mode = "deterministic_fallback"
            warning = (
                f"Gemini AI audit failed ({exc}); returned deterministic Pandas audit "
                "with matched cleaning rules."
            )
    else:
        ai_mode = "deterministic_fallback"
        warning = (
            "GOOGLE_API_KEY is not configured in .env. Returned deterministic Pandas audit "
            "and local rule matches."
        )

    if report_data is None:
        report_data = _build_deterministic_issues(audit_stats, df)

    summary = str(report_data.get("summary", ""))
    issues = report_data.get("issues", [])
    full_script = str(report_data.get("full_cleaning_script", ""))
    report_markdown = _format_markdown_report(summary, issues, full_script)

    return {
        "audit_stats": audit_stats,
        "retrieved_rules": retrieved_rules,
        "retrieval_mode": retrieval_mode,
        "ai_mode": ai_mode,
        "warning": warning,
        "summary": summary,
        "issues": issues,
        "full_cleaning_script": full_script,
        "report_markdown": report_markdown,
    }
