"""CSV auditor: deterministic Pandas checks, ChromaDB RAG rule lookup, and Gemini structured audit."""

from __future__ import annotations

import hashlib
import json
import math
import re
import warnings
from pathlib import Path
from typing import Any, Literal, Optional

import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from backend.app.schemas import AuditIssue
from modal.services.llm_provider import (
    get_chroma_persist_dir,
    get_cleaning_rules_path,
    get_embeddings,
    get_llm,
    is_api_key_configured,
)
from modal.services.response_utils import extract_text_from_response

_NON_NEGATIVE_COLUMN_HINTS = {
    "age",
    "fare",
    "price",
    "cost",
    "amount",
    "qty",
    "quantity",
    "count",
    "sibsp",
    "parch",
    "survived",
    "pclass",
    "salary",
    "income",
    "revenue",
    "weight",
    "height",
    "distance",
    "duration",
    "population",
    "passengerid",
}

_BINARY_COLUMN_HINTS = {
    "survived",
    "is_active",
    "active",
    "flag",
    "churn",
    "target",
    "label",
    "approved",
}

_ID_COLUMN_HINTS = {"id", "passengerid", "user_id", "customer_id", "order_id", "record_id"}


class LLMAuditIssue(BaseModel):
    """Structured issue schema expected from Gemini."""

    title: str = Field(..., min_length=1)
    severity: Literal["high", "medium", "low", "info"] = "medium"
    category: Literal["data_error", "statistical_observation", "dataset_characteristic"] = (
        "data_error"
    )
    column: Optional[str] = None
    affected_count: Optional[int] = None
    missing_percentage: Optional[float] = None
    why_detected: str = ""
    description: str = Field(..., min_length=1)
    rule_applied: str = ""
    pandas_command: str = ""


class LLMAuditReport(BaseModel):
    """Top-level structured audit report schema expected from Gemini."""

    summary: str = Field(..., min_length=1)
    issues: list[LLMAuditIssue] = Field(default_factory=list)
    full_cleaning_script: str = ""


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


def _column_tokens(col_name: str) -> set[str]:
    """Split a column name into lowercase semantic tokens."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", col_name)
    return {tok for tok in re.split(r"[^a-zA-Z0-9]+", spaced.lower()) if tok}


def _is_non_negative_domain(col_name: str) -> bool:
    """Return True if column name represents a naturally non-negative quantity."""
    lower = col_name.strip().lower()
    if lower in _NON_NEGATIVE_COLUMN_HINTS:
        return True
    tokens = _column_tokens(col_name)
    return bool(tokens & _NON_NEGATIVE_COLUMN_HINTS)


def _is_id_column_name(col_name: str) -> bool:
    """Return True if column name indicates a record identifier."""
    lower = col_name.strip().lower()
    if lower in _ID_COLUMN_HINTS or lower.endswith("_id") or lower.endswith("id"):
        return lower not in {"valid", "invalid", "liquid", "grid"}
    return False


def _load_rule_documents(rules_path: Path) -> list[Document]:
    """Parse cleaning_rules.txt into one LangChain Document per unique rule block."""
    if not rules_path.exists():
        return []
    raw_text = rules_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    blocks = [block.strip() for block in re.split(r"\n\s*\n", raw_text) if block.strip()]
    docs: list[Document] = []
    seen_ids: set[str] = set()
    for idx, block in enumerate(blocks):
        first_line = block.splitlines()[0]
        match = re.match(r"\[(RULE-\d+)\]\s*(.*)", first_line)
        rule_id = match.group(1) if match else f"RULE-{idx + 1:03d}"
        if rule_id in seen_ids:
            rule_id = f"{rule_id}-{idx + 1}"
        seen_ids.add(rule_id)
        title = match.group(2).strip() if match else first_line[:80]
        docs.append(
            Document(
                page_content=block,
                metadata={"rule_id": rule_id, "title": title, "source": str(rules_path.name)},
            )
        )
    return docs


def _compute_file_hash(rules_path: Path) -> str:
    """Compute SHA-256 hash of cleaning_rules.txt to detect rule content changes."""
    if not rules_path.exists():
        return ""
    return hashlib.sha256(rules_path.read_bytes()).hexdigest()


def _get_or_create_vector_store(rules_path: Path, persist_dir: Path) -> Chroma:
    """Load or rebuild the persisted ChromaDB collection when rules change."""
    persist_dir.mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings()
    docs = _load_rule_documents(rules_path)
    current_hash = _compute_file_hash(rules_path)
    hash_file = persist_dir / ".rules_hash"
    previous_hash = hash_file.read_text(encoding="utf-8").strip() if hash_file.exists() else ""

    vector_store = Chroma(
        collection_name="cleaning_rules",
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )

    existing_count = vector_store._collection.count()
    needs_refresh = bool(docs) and (existing_count != len(docs) or current_hash != previous_hash)

    if needs_refresh:
        if existing_count > 0:
            existing_ids = vector_store._collection.get().get("ids", [])
            if existing_ids:
                vector_store._collection.delete(ids=existing_ids)
        ids = [doc.metadata["rule_id"] for doc in docs]
        vector_store.add_documents(documents=docs, ids=ids)
        hash_file.write_text(current_hash, encoding="utf-8")

    return vector_store


def run_deterministic_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Run deterministic Pandas quality, statistical, and structural checks on a DataFrame."""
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
        if str(col) not in empty_columns and int(df[col].nunique(dropna=False)) <= 1
    ]

    # Flag truly messy headers (spaces, leading/trailing whitespace, or special symbols)
    messy_column_names = [
        str(col)
        for col in df.columns
        if str(col) != str(col).strip() or bool(re.search(r"[^a-zA-Z0-9_]", str(col)))
    ]

    whitespace_issues: dict[str, int] = {}
    inconsistent_casing_columns: list[str] = []
    numeric_as_string_columns: list[str] = []
    date_as_string_columns: list[str] = []
    high_cardinality_columns: dict[str, dict[str, Any]] = {}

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
            unique_stripped = int(stripped.nunique())
            unique_lower = int(stripped.str.lower().nunique())
            # Flag casing inconsistencies when equivalent strings differ only by case
            if unique_stripped > unique_lower and unique_lower <= 50:
                inconsistent_casing_columns.append(col_name)

            if len(non_null) >= 20 and unique_stripped > 20:
                card_ratio = round(unique_stripped / len(non_null), 4)
                if card_ratio >= 0.5:
                    high_cardinality_columns[col_name] = {
                        "unique_count": unique_stripped,
                        "non_null_count": int(len(non_null)),
                        "uniqueness_ratio": card_ratio,
                    }

            # Check if object column actually holds formatted numbers like "$1,250.00" or "45%"
            cleaned_num = stripped.str.replace(r"[$,%\s,]", "", regex=True)
            parsed_num = pd.to_numeric(cleaned_num, errors="coerce")
            if float(parsed_num.notna().mean()) >= 0.8:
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
    skewed_columns: dict[str, float] = {}
    negative_value_columns: dict[str, int] = {}
    invalid_negative_columns: dict[str, int] = {}

    for col in df.select_dtypes(include=["number"]).columns:
        col_name = str(col)
        series = df[col].dropna()
        if series.empty:
            numeric_summary[col_name] = {"count": 0}
            continue

        q25 = _safe_float(series.quantile(0.25))
        q75 = _safe_float(series.quantile(0.75))
        skew_val = _safe_float(series.skew()) if len(series) >= 3 else None
        nunique_val = int(series.nunique())

        iqr_outliers = 0
        if q25 is not None and q75 is not None and nunique_val > 4 and not _is_id_column_name(col_name):
            iqr = q75 - q25
            if iqr > 0:
                lower = q25 - 1.5 * iqr
                upper = q75 + 1.5 * iqr
                iqr_outliers = int(((series < lower) | (series > upper)).sum())
        if iqr_outliers > 0:
            outlier_columns[col_name] = iqr_outliers

        if skew_val is not None and abs(skew_val) > 1.0 and nunique_val > 5 and not _is_id_column_name(col_name):
            skewed_columns[col_name] = skew_val

        neg_count = int((series < 0).sum())
        if neg_count > 0:
            negative_value_columns[col_name] = neg_count
            if _is_non_negative_domain(col_name):
                invalid_negative_columns[col_name] = neg_count

        numeric_summary[col_name] = {
            "count": int(series.count()),
            "mean": _safe_float(series.mean()),
            "std": _safe_float(series.std()),
            "min": _safe_float(series.min()),
            "q25": q25,
            "median": _safe_float(series.median()),
            "q75": q75,
            "max": _safe_float(series.max()),
            "skew": skew_val,
            "iqr_outliers": iqr_outliers,
            "negative_count": neg_count,
        }

    # Dynamic structural & domain checks (identifiers, binary flags, low-cardinality categories, sparse cols)
    identifier_checks: list[dict[str, Any]] = []
    binary_checks: list[dict[str, Any]] = []
    categorical_profiles: list[dict[str, Any]] = []

    for col in df.columns:
        col_name = str(col)
        series = df[col]
        non_null = series.dropna()
        nunique_val = int(non_null.nunique())
        missing_cnt = missing_counts[col_name]

        # Identifier check
        if _is_id_column_name(col_name) or (row_count > 10 and nunique_val == row_count and missing_cnt == 0 and pd.api.types.is_integer_dtype(series)):
            duplicate_id_count = int(non_null.duplicated().sum())
            identifier_checks.append(
                {
                    "column": col_name,
                    "is_unique": bool(non_null.is_unique and missing_cnt == 0),
                    "duplicate_count": duplicate_id_count,
                    "missing_count": missing_cnt,
                    "unique_count": nunique_val,
                }
            )
            continue

        # Binary check
        lower_col = col_name.strip().lower()
        is_binary_candidate = (
            lower_col in _BINARY_COLUMN_HINTS
            or lower_col.startswith("is_")
            or lower_col.startswith("has_")
            or (pd.api.types.is_bool_dtype(series))
            or (
                pd.api.types.is_numeric_dtype(series)
                and 1 <= nunique_val <= 2
                and set(non_null.unique()).issubset({0, 1, 0.0, 1.0})
            )
        )
        if is_binary_candidate and pd.api.types.is_numeric_dtype(series):
            distinct_vals = sorted([v.item() if hasattr(v, "item") else v for v in non_null.unique()])
            invalid_vals = [v for v in distinct_vals if v not in {0, 1, 0.0, 1.0}]
            binary_checks.append(
                {
                    "column": col_name,
                    "distinct_values": distinct_vals[:10],
                    "is_valid_binary": len(invalid_vals) == 0,
                    "invalid_values": invalid_vals[:10],
                    "missing_count": missing_cnt,
                }
            )
            continue

        # Low-cardinality categorical or discrete class profile (e.g. Pclass, Sex, Embarked)
        if 2 <= nunique_val <= 12 and not pd.api.types.is_float_dtype(series):
            val_counts = non_null.value_counts().head(10).to_dict()
            clean_counts = {
                str(k): int(v) for k, v in val_counts.items()
            }
            categorical_profiles.append(
                {
                    "column": col_name,
                    "unique_count": nunique_val,
                    "missing_count": missing_cnt,
                    "value_counts": clean_counts,
                }
            )

    sparse_columns = {
        str(col): missing_percentages[str(col)]
        for col in df.columns
        if missing_percentages[str(col)] > 50.0 and str(col) not in empty_columns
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
        "skewed_columns": skewed_columns,
        "negative_value_columns": negative_value_columns,
        "invalid_negative_columns": invalid_negative_columns,
        "sparse_columns": sparse_columns,
        "high_cardinality_columns": high_cardinality_columns,
        "identifier_checks": identifier_checks,
        "binary_checks": binary_checks,
        "categorical_profiles": categorical_profiles,
        "numeric_summary": numeric_summary,
    }


def _detected_rule_topics(audit: dict[str, Any]) -> list[tuple[str, str]]:
    """Return (rule_id_hint, search_phrase) pairs strictly for issues present in the dataset."""
    topics: list[tuple[str, str]] = []

    has_numeric_missing = any(
        cnt > 0 and col in audit["numeric_summary"]
        for col, cnt in audit["missing_counts"].items()
    )
    has_text_missing = any(
        cnt > 0 and col not in audit["numeric_summary"] and col not in audit["empty_columns"]
        for col, cnt in audit["missing_counts"].items()
    )

    if has_numeric_missing:
        topics.append(("RULE-001", "missing values numeric columns median mean fillna"))
    if has_text_missing:
        topics.append(("RULE-002", "missing values categorical text columns mode unknown"))
    if audit["duplicate_rows"] > 0 or any(not chk["is_unique"] for chk in audit["identifier_checks"]):
        topics.append(("RULE-003", "duplicate rows duplicate primary keys drop_duplicates"))
    if audit["numeric_as_string_columns"]:
        topics.append(("RULE-004", "incorrect data types numeric stored as string currency to_numeric"))
    if audit["date_as_string_columns"]:
        topics.append(("RULE-005", "incorrect data types dates stored as string to_datetime"))
    if audit["whitespace_issues"] or audit["inconsistent_casing_columns"]:
        topics.append(("RULE-006", "leading trailing whitespace inconsistent string casing strip"))
    if audit["constant_columns"]:
        topics.append(("RULE-007", "constant zero variance columns drop"))
    if audit["negative_value_columns"] or any(not chk["is_valid_binary"] for chk in audit["binary_checks"]):
        topics.append(("RULE-008", "domain invalid negative out of range values"))
    if audit["messy_column_names"]:
        topics.append(("RULE-009", "messy non-standard column names snake_case"))
    if audit["empty_rows"] > 0 or audit["empty_columns"]:
        topics.append(("RULE-010", "empty rows completely empty columns dropna all"))
    if audit["outlier_columns"] or audit["skewed_columns"]:
        topics.append(("RULE-011", "statistical outliers skewed numeric distributions IQR"))
    if audit["sparse_columns"]:
        topics.append(("RULE-012", "high missingness naturally sparse columns"))
    if audit["identifier_checks"] or audit["high_cardinality_columns"]:
        topics.append(("RULE-013", "unique identifiers high cardinality text columns"))
    if audit["binary_checks"] or audit["categorical_profiles"]:
        topics.append(("RULE-014", "binary discrete categorical value validation"))

    return topics


def _retrieve_rules_via_rag(
    audit: dict[str, Any], rules_path: Path, persist_dir: Path
) -> tuple[list[dict[str, str]], str]:
    """Retrieve only cleaning rules relevant to detected findings using ChromaDB or keyword fallback."""
    all_docs = _load_rule_documents(rules_path)
    if not all_docs:
        return [], "none"

    topics = _detected_rule_topics(audit)
    if not topics:
        return [], "none"

    docs_by_id = {doc.metadata["rule_id"]: doc for doc in all_docs}

    if is_api_key_configured():
        try:
            vector_store = _get_or_create_vector_store(rules_path, persist_dir)
            selected_docs: dict[str, Document] = {}

            for _, topic_query in topics:
                try:
                    scored = vector_store.similarity_search_with_relevance_scores(
                        topic_query, k=min(2, len(all_docs))
                    )
                    for doc, score in scored:
                        rid = doc.metadata.get("rule_id", "")
                        if score >= 0.35 or len(selected_docs) == 0:
                            selected_docs[rid] = doc
                except Exception:
                    matched = vector_store.similarity_search(topic_query, k=1)
                    for doc in matched:
                        rid = doc.metadata.get("rule_id", "")
                        selected_docs[rid] = doc

            if selected_docs:
                rules = [
                    {
                        "rule_id": doc.metadata.get("rule_id", "RULE"),
                        "title": doc.metadata.get("title", "Cleaning Rule"),
                        "content": doc.page_content,
                    }
                    for doc in selected_docs.values()
                ]
                return rules, "chromadb"
        except Exception:
            pass

    # Keyword-based fallback: match only rules whose text/IDs match detected issue topics (never unrelated rules)
    matched_ids: list[str] = []
    seen: set[str] = set()
    for hint_id, topic_query in topics:
        if hint_id in docs_by_id and hint_id not in seen:
            matched_ids.append(hint_id)
            seen.add(hint_id)
            continue

        query_terms = set(re.findall(r"[a-z0-9_]+", topic_query.lower()))
        best_doc: Optional[Document] = None
        best_score = 0
        for doc in all_docs:
            doc_terms = set(re.findall(r"[a-z0-9_]+", doc.page_content.lower()))
            score = len(query_terms & doc_terms)
            if score > best_score:
                best_score = score
                best_doc = doc
        if best_doc and best_score > 0:
            rid = best_doc.metadata.get("rule_id", "")
            if rid and rid not in seen:
                matched_ids.append(rid)
                seen.add(rid)

    rules = [
        {
            "rule_id": docs_by_id[rid].metadata.get("rule_id", rid),
            "title": docs_by_id[rid].metadata.get("title", "Cleaning Rule"),
            "content": docs_by_id[rid].page_content,
        }
        for rid in matched_ids
        if rid in docs_by_id
    ]
    return rules, "keyword_fallback"


def _build_deterministic_issues(audit: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    """Build categorized plain-English issues, observations, and Pandas commands from Pandas findings."""
    issues: list[dict[str, Any]] = []
    script_lines: list[str] = ["import pandas as pd", ""]

    # --- Category A: Actual Data-Quality Errors ---
    if audit["empty_rows"] > 0 or audit["empty_columns"]:
        cmd = "df = df.dropna(how='all').dropna(axis=1, how='all')"
        affected = audit["empty_rows"] + len(audit["empty_columns"])
        issues.append(
            {
                "title": "Completely Empty Rows or Columns",
                "severity": "medium",
                "category": "data_error",
                "column": ", ".join(audit["empty_columns"]) if audit["empty_columns"] else None,
                "affected_count": affected,
                "missing_percentage": None,
                "why_detected": "Detected rows or columns where 100% of values are null.",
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
                "category": "data_error",
                "column": ", ".join(audit["messy_column_names"]),
                "affected_count": len(audit["messy_column_names"]),
                "missing_percentage": None,
                "why_detected": "Column headers contain spaces, leading/trailing whitespace, or special symbols.",
                "description": (
                    f"Columns {audit['messy_column_names']} contain spaces or special characters "
                    "that can complicate programmatic Pandas indexing."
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
                "category": "data_error",
                "column": None,
                "affected_count": audit["duplicate_rows"],
                "missing_percentage": None,
                "why_detected": "df.duplicated().sum() returned a non-zero count of identical rows.",
                "description": (
                    f"Found {audit['duplicate_rows']} exact duplicate row(s) out of "
                    f"{audit['row_count']} total rows, which can double-count metrics."
                ),
                "rule_applied": "RULE-003",
                "pandas_command": cmd,
            }
        )
        script_lines.append(cmd)

    for id_chk in audit["identifier_checks"]:
        col = id_chk["column"]
        if not id_chk["is_unique"]:
            dup_cnt = id_chk["duplicate_count"]
            miss_cnt = id_chk["missing_count"]
            cmd = f"df[df[{col!r}].duplicated(keep=False) | df[{col!r}].isna()]"
            issues.append(
                {
                    "title": f"Identifier Integrity Issue in '{col}'",
                    "severity": "high",
                    "category": "data_error",
                    "column": col,
                    "affected_count": dup_cnt + miss_cnt,
                    "missing_percentage": audit["missing_percentages"].get(col),
                    "why_detected": "Identifier column failed uniqueness or completeness verification.",
                    "description": (
                        f"Identifier '{col}' has {dup_cnt} duplicate value(s) and {miss_cnt} missing value(s). "
                        "Inspect conflicting rows before dropping."
                    ),
                    "rule_applied": "RULE-003",
                    "pandas_command": cmd,
                }
            )
            script_lines.append(cmd)

    for bin_chk in audit["binary_checks"]:
        col = bin_chk["column"]
        if not bin_chk["is_valid_binary"]:
            cmd = f"df[{col!r}].value_counts(dropna=False)"
            issues.append(
                {
                    "title": f"Unexpected Binary Values in '{col}'",
                    "severity": "high",
                    "category": "data_error",
                    "column": col,
                    "affected_count": None,
                    "missing_percentage": audit["missing_percentages"].get(col),
                    "why_detected": f"Binary column contains values outside {{0, 1}}: {bin_chk['invalid_values']}.",
                    "description": (
                        f"Column '{col}' contains unexpected values {bin_chk['invalid_values']} "
                        f"alongside expected binary values."
                    ),
                    "rule_applied": "RULE-014",
                    "pandas_command": cmd,
                }
            )

    for col in audit["numeric_as_string_columns"]:
        cmd = (
            f"df[{col!r}] = pd.to_numeric("
            f"df[{col!r}].astype(str).str.replace(r'[$,%\\s,]', '', regex=True), errors='coerce')"
        )
        issues.append(
            {
                "title": f"Numeric Values Stored as Text in '{col}'",
                "severity": "high",
                "category": "data_error",
                "column": col,
                "affected_count": audit["row_count"] - audit["missing_counts"].get(col, 0),
                "missing_percentage": None,
                "why_detected": "Column has text/object dtype, but >=80% of values parse cleanly after stripping formatting symbols.",
                "description": (
                    f"Column '{col}' has dtype '{audit['dtypes'].get(col)}' but stores formatted numbers "
                    "(such as currency symbols, commas, or percentages)."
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
                "category": "data_error",
                "column": col,
                "affected_count": audit["row_count"] - audit["missing_counts"].get(col, 0),
                "missing_percentage": None,
                "why_detected": "Column has text/object dtype, but >=80% of sampled values parse as valid datetimes.",
                "description": f"Column '{col}' stores dates as strings instead of datetime64.",
                "rule_applied": "RULE-005",
                "pandas_command": cmd,
            }
        )
        script_lines.append(cmd)

    for col, ws_count in audit["whitespace_issues"].items():
        if col in audit["inconsistent_casing_columns"]:
            cmd = f"df[{col!r}] = df[{col!r}].where(df[{col!r}].isna(), df[{col!r}].astype(str).str.strip().str.title())"
        else:
            cmd = f"df[{col!r}] = df[{col!r}].where(df[{col!r}].isna(), df[{col!r}].astype(str).str.strip())"
        issues.append(
            {
                "title": f"Leading/Trailing Whitespace in '{col}'",
                "severity": "low",
                "category": "data_error",
                "column": col,
                "affected_count": ws_count,
                "missing_percentage": None,
                "why_detected": "Compared non-null string values against .str.strip() and found differing lengths.",
                "description": (
                    f"Column '{col}' has {ws_count} value(s) with extra leading or trailing whitespace, "
                    "which can break exact matching and grouping."
                ),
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
                "category": "data_error",
                "column": col,
                "affected_count": None,
                "missing_percentage": None,
                "why_detected": "Distinct string count dropped after normalizing values with .str.lower().",
                "description": f"Column '{col}' contains mixed letter casing for equivalent categories.",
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
            # High-missingness / naturally sparse column — do NOT delete rows or columns silently
            cmd = f"df['has_' + {col!r}.lower()] = df[{col!r}].notna().astype(int)  # or df[{col!r}].fillna('Unknown')"
            issues.append(
                {
                    "title": f"High Missingness in '{col}' ({pct}%)",
                    "severity": "medium",
                    "category": "dataset_characteristic" if pct >= 70.0 else "data_error",
                    "column": col,
                    "affected_count": missing_cnt,
                    "missing_percentage": pct,
                    "why_detected": f"Detected {missing_cnt} null values out of {audit['row_count']} rows ({pct}%).",
                    "description": (
                        f"Column '{col}' is missing {missing_cnt} value(s) ({pct}%). "
                        "Dropping rows would remove most of your dataset; prefer creating a presence flag, "
                        "imputing `'Unknown'`, or dropping only this column if unnecessary."
                    ),
                    "rule_applied": "RULE-012",
                    "pandas_command": cmd,
                }
            )
            continue

        if is_numeric:
            stats = audit["numeric_summary"].get(col, {})
            skew_val = stats.get("skew")
            is_skewed = skew_val is not None and abs(skew_val) > 0.5
            impute_fn = "median" if (is_skewed or col in audit["outlier_columns"]) else "mean"
            cmd = f"df[{col!r}] = df[{col!r}].fillna(df[{col!r}].{impute_fn}())"
            reason = (
                f"Median imputation is recommended because '{col}' is skewed or contains outliers, "
                "preserving existing rows without mean distortion."
                if impute_fn == "median"
                else f"Mean imputation is suitable because '{col}' is roughly symmetric, preserving existing rows."
            )
            rule = "RULE-001"
        else:
            cmd = f"df[{col!r}] = df[{col!r}].fillna(df[{col!r}].mode()[0])"
            reason = (
                f"Mode imputation (or filling with `'Unknown'`) preserves all {audit['row_count']} rows "
                "for downstream categorical analysis."
            )
            rule = "RULE-002"

        issues.append(
            {
                "title": f"Missing Values in '{col}'",
                "severity": "high" if pct >= 15.0 else "medium",
                "category": "data_error",
                "column": col,
                "affected_count": missing_cnt,
                "missing_percentage": pct,
                "why_detected": f"df[{col!r}].isna().sum() found {missing_cnt} missing value(s) ({pct}%).",
                "description": f"Column '{col}' has {missing_cnt} missing value(s) ({pct}% of rows). {reason}",
                "rule_applied": rule,
                "pandas_command": cmd,
            }
        )
        script_lines.append(cmd)

    for col, neg_cnt in audit["negative_value_columns"].items():
        is_invalid_domain = col in audit["invalid_negative_columns"]
        cmd = f"df[df[{col!r}] < 0]  # Inspect first; filter with: df = df[df[{col!r}].isna() | (df[{col!r}] >= 0)]"
        issues.append(
            {
                "title": f"Negative Values in '{col}'",
                "severity": "high" if is_invalid_domain else "info",
                "category": "data_error" if is_invalid_domain else "statistical_observation",
                "column": col,
                "affected_count": neg_cnt,
                "missing_percentage": None,
                "why_detected": f"Found {neg_cnt} numeric value(s) less than 0 in '{col}'.",
                "description": (
                    f"Column '{col}' contains {neg_cnt} negative value(s), which is likely invalid for "
                    "a non-negative quantity. Inspect those rows before filtering them out."
                    if is_invalid_domain
                    else f"Column '{col}' contains {neg_cnt} negative value(s); verify whether negatives are valid in your domain."
                ),
                "rule_applied": "RULE-008",
                "pandas_command": cmd,
            }
        )
        if is_invalid_domain:
            script_lines.append(f"# Review before filtering: df = df[df[{col!r}].isna() | (df[{col!r}] >= 0)]")

    for col in audit["constant_columns"]:
        cmd = f"df = df.drop(columns=[{col!r}])"
        issues.append(
            {
                "title": f"Zero-Variance Constant Column '{col}'",
                "severity": "low",
                "category": "data_error",
                "column": col,
                "affected_count": audit["row_count"],
                "missing_percentage": None,
                "why_detected": "Column has <= 1 unique value across all rows.",
                "description": (
                    f"Column '{col}' contains the same value in every row and adds no analytical signal. "
                    "Drop only if not needed as metadata."
                ),
                "rule_applied": "RULE-007",
                "pandas_command": cmd,
            }
        )
        script_lines.append(cmd)

    # --- Category B: Statistical Observations (INFO, do not require automatic deletion) ---
    for col, outlier_cnt in audit["outlier_columns"].items():
        stats = audit["numeric_summary"].get(col, {})
        q25 = stats.get("q25")
        q75 = stats.get("q75")
        cmd = (
            f"q1, q3 = df[{col!r}].quantile([0.25, 0.75]); iqr = q3 - q1; "
            f"df[(df[{col!r}] < q1 - 1.5 * iqr) | (df[{col!r}] > q3 + 1.5 * iqr)]"
        )
        issues.append(
            {
                "title": f"Statistical Outliers Observed in '{col}'",
                "severity": "info",
                "category": "statistical_observation",
                "column": col,
                "affected_count": outlier_cnt,
                "missing_percentage": None,
                "why_detected": f"Values fall outside [Q1 - 1.5×IQR, Q3 + 1.5×IQR] (Q1={q25}, Q3={q75}).",
                "description": (
                    f"Column '{col}' has {outlier_cnt} value(s) outside the 1.5×IQR fence "
                    f"(min={stats.get('min')}, median={stats.get('median')}, max={stats.get('max')}). "
                    "These may be valid extreme observations; inspect before clipping."
                ),
                "rule_applied": "RULE-011",
                "pandas_command": cmd,
            }
        )

    for col, skew_val in audit["skewed_columns"].items():
        if col in audit["outlier_columns"]:
            continue
        issues.append(
            {
                "title": f"Skewed Distribution in '{col}'",
                "severity": "info",
                "category": "statistical_observation",
                "column": col,
                "affected_count": None,
                "missing_percentage": None,
                "why_detected": f"Sample skewness is {skew_val} (|skew| > 1.0).",
                "description": (
                    f"Column '{col}' has a skewed distribution (skew={skew_val}). "
                    "Prefer median and IQR over mean when summarizing or imputing."
                ),
                "rule_applied": "RULE-011",
                "pandas_command": f"df[{col!r}].describe()",
            }
        )

    # --- Category C: Dataset Characteristics (INFO) ---
    for id_chk in audit["identifier_checks"]:
        if id_chk["is_unique"]:
            col = id_chk["column"]
            issues.append(
                {
                    "title": f"Unique Identifier Column '{col}'",
                    "severity": "info",
                    "category": "dataset_characteristic",
                    "column": col,
                    "affected_count": id_chk["unique_count"],
                    "missing_percentage": 0.0,
                    "why_detected": f"Verified df[{col!r}].is_unique is True with 0 missing values.",
                    "description": (
                        f"Column '{col}' contains {id_chk['unique_count']} unique non-null identifiers "
                        "and behaves as a valid primary key."
                    ),
                    "rule_applied": "RULE-013",
                    "pandas_command": f"df[{col!r}].is_unique",
                }
            )

    for col, info in audit["high_cardinality_columns"].items():
        issues.append(
            {
                "title": f"High-Cardinality Text Column '{col}'",
                "severity": "info",
                "category": "dataset_characteristic",
                "column": col,
                "affected_count": info["unique_count"],
                "missing_percentage": audit["missing_percentages"].get(col),
                "why_detected": (
                    f"{info['unique_count']} distinct values across {info['non_null_count']} non-null rows "
                    f"({round(info['uniqueness_ratio'] * 100, 1)}% unique)."
                ),
                "description": (
                    f"Column '{col}' is a high-cardinality identifier or free-text field; "
                    "no cleaning error detected."
                ),
                "rule_applied": "RULE-013",
                "pandas_command": f"df[{col!r}].nunique()",
            }
        )

    for bin_chk in audit["binary_checks"]:
        if bin_chk["is_valid_binary"]:
            col = bin_chk["column"]
            issues.append(
                {
                    "title": f"Valid Binary Column '{col}'",
                    "severity": "info",
                    "category": "dataset_characteristic",
                    "column": col,
                    "affected_count": bin_chk["missing_count"],
                    "missing_percentage": audit["missing_percentages"].get(col),
                    "why_detected": f"All non-null values belong to binary set {bin_chk['distinct_values']}.",
                    "description": (
                        f"Column '{col}' contains only binary values {bin_chk['distinct_values']} "
                        "as recorded in the uploaded file (values reflect uploaded file contents, not external verification)."
                    ),
                    "rule_applied": "RULE-014",
                    "pandas_command": f"df[{col!r}].value_counts(dropna=False)",
                }
            )

    error_count = sum(1 for item in issues if item["category"] == "data_error")
    obs_count = sum(1 for item in issues if item["category"] != "data_error")
    if error_count == 0 and obs_count == 0:
        summary = (
            f"Scanned {audit['row_count']} rows across {audit['column_count']} columns. "
            "No missing values, duplicate rows, or formatting errors were detected."
        )
    else:
        summary = (
            f"Scanned {audit['row_count']} rows across {audit['column_count']} columns: "
            f"found {error_count} data-quality issue(s) and {obs_count} statistical/structural observation(s). "
            "All counts reflect the uploaded CSV file."
        )

    if len(script_lines) <= 2:
        full_script = "# No automatic destructive cleaning commands needed — inspect observations before modifying data."
    else:
        full_script = "\n".join(script_lines)

    return {
        "summary": summary,
        "issues": issues,
        "full_cleaning_script": full_script,
    }


def _strip_json_wrappers(raw_text: str) -> str:
    """Strip Markdown fences and locate the outermost JSON object."""
    cleaned = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        return fenced.group(1).strip()

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return cleaned[first_brace : last_brace + 1].strip()
    return cleaned


def _extract_json_from_response(raw_response: Any) -> Optional[dict[str, Any]]:
    """Normalize any LLM response (AIMessage, content blocks, string, dict) and parse JSON."""
    if isinstance(raw_response, LLMAuditReport):
        return raw_response.model_dump()
    if isinstance(raw_response, dict) and "issues" in raw_response and "summary" in raw_response:
        return raw_response

    text = extract_text_from_response(raw_response)
    if not text:
        return None

    candidate = _strip_json_wrappers(text)
    for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
        try:
            parsed = json.loads(attempt)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _validate_report_payload(payload: Any) -> LLMAuditReport:
    """Validate an LLM audit dictionary or model against LLMAuditReport."""
    if isinstance(payload, LLMAuditReport):
        return payload
    if isinstance(payload, dict):
        return LLMAuditReport.model_validate(payload)
    raise ValueError("Parsed LLM output is not a structured audit object.")


def _reconcile_with_deterministic_findings(
    llm_report: LLMAuditReport,
    audit: dict[str, Any],
    df: pd.DataFrame,
) -> dict[str, Any]:
    """Ensure Pandas remains source of truth for numbers/columns and no real findings are lost."""
    deterministic = _build_deterministic_issues(audit, df)
    valid_columns = set(audit["columns"])
    valid_columns_lower = {c.lower(): c for c in audit["columns"]}

    reconciled_issues: list[dict[str, Any]] = []
    covered_keys: set[tuple[Optional[str], str]] = set()

    for issue in llm_report.issues:
        item = issue.model_dump()

        # Validate/canonicalize column name against actual DataFrame columns
        col = item.get("column")
        if col:
            col_clean = str(col).strip()
            if col_clean in valid_columns:
                item["column"] = col_clean
            elif col_clean.lower() in valid_columns_lower:
                item["column"] = valid_columns_lower[col_clean.lower()]
            elif "," in col_clean:
                parts = [p.strip() for p in col_clean.split(",") if p.strip() in valid_columns]
                item["column"] = ", ".join(parts) if parts else None
            else:
                item["column"] = None

        target_col = item["column"]
        # Anchor missing-value statistics strictly to Pandas counts
        if target_col and target_col in audit["missing_counts"] and "missing" in item["title"].lower():
            actual_missing = audit["missing_counts"][target_col]
            if actual_missing == 0:
                # Gemini hallucinated missing values on a complete column -> discard
                continue
            item["affected_count"] = actual_missing
            item["missing_percentage"] = audit["missing_percentages"][target_col]

        if not item.get("why_detected"):
            item["why_detected"] = "Identified from deterministic Pandas audit metrics and RAG rules."

        reconciled_issues.append(item)
        covered_keys.add((item.get("column"), item.get("rule_applied", "").upper()))

    # Merge any deterministic findings omitted by Gemini so no actual finding is ever lost
    for det_issue in deterministic["issues"]:
        det_key = (det_issue.get("column"), det_issue.get("rule_applied", "").upper())
        # Also avoid duplicating if Gemini covered the same column & category
        same_col_and_error = any(
            existing.get("column") == det_issue.get("column")
            and existing.get("category") == det_issue.get("category")
            and det_issue.get("rule_applied") == existing.get("rule_applied")
            for existing in reconciled_issues
        )
        if det_key not in covered_keys and not same_col_and_error:
            reconciled_issues.append(det_issue)

    validated_issues = [AuditIssue.model_validate(item).model_dump() for item in reconciled_issues]
    full_script = llm_report.full_cleaning_script.strip() or deterministic["full_cleaning_script"]

    return {
        "summary": llm_report.summary.strip(),
        "issues": validated_issues,
        "full_cleaning_script": full_script,
    }


def _invoke_gemini_structured(
    llm: Any,
    system_prompt: str,
    user_prompt: str,
) -> LLMAuditReport:
    """Invoke Gemini using structured output first, with content-block parsing and one retry."""
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    last_error: Optional[Exception] = None

    # Attempt 1: Native LangChain/Gemini structured output (json_schema -> function_calling)
    if hasattr(llm, "with_structured_output"):
        for method in ("json_schema", "function_calling"):
            try:
                structured_llm = llm.with_structured_output(
                    LLMAuditReport, method=method, include_raw=True
                )
                result = structured_llm.invoke(messages)
                if isinstance(result, dict):
                    parsed_obj = result.get("parsed")
                    if parsed_obj is not None:
                        return _validate_report_payload(parsed_obj)
                    raw_msg = result.get("raw")
                    extracted = _extract_json_from_response(raw_msg)
                    if extracted is not None:
                        return _validate_report_payload(extracted)
                    if result.get("parsing_error"):
                        last_error = result["parsing_error"]
                elif result is not None:
                    return _validate_report_payload(result)
            except Exception as exc:
                last_error = exc

    # Attempt 2: Direct invoke + content-block normalization + JSON extraction
    try:
        raw_response = llm.invoke(messages)
        extracted = _extract_json_from_response(raw_response)
        if extracted is not None:
            return _validate_report_payload(extracted)
        last_error = ValueError("LLM response did not contain valid structured audit JSON.")
    except Exception as exc:
        raw_response = None
        last_error = exc

    # Attempt 3: Controlled single retry asking Gemini to repair/output strict JSON only
    repair_prompt = (
        f"Your previous response could not be parsed as valid JSON ({last_error}). "
        "Return ONLY a single raw JSON object (no markdown, no explanation) matching: "
        '{"summary": str, "issues": [{"title": str, "severity": "high"|"medium"|"low"|"info", '
        '"category": "data_error"|"statistical_observation"|"dataset_characteristic", '
        '"column": str|null, "affected_count": int|null, "missing_percentage": float|null, '
        '"why_detected": str, "description": str, "rule_applied": str, "pandas_command": str}], '
        '"full_cleaning_script": str}.'
    )
    retry_response = llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt), HumanMessage(content=repair_prompt)]
    )
    extracted_retry = _extract_json_from_response(retry_response)
    if extracted_retry is not None:
        return _validate_report_payload(extracted_retry)

    raise ValueError(f"LLM response did not contain valid structured audit JSON ({last_error}).")


def _generate_llm_report(
    audit: dict[str, Any],
    retrieved_rules: list[dict[str, str]],
    sample_rows: list[dict[str, Any]],
    df: pd.DataFrame,
) -> dict[str, Any]:
    """Use Gemini LLM + retrieved RAG rules + Pandas findings to produce a validated audit report."""
    llm = get_llm(temperature=0.1)
    rules_text = "\n\n".join(rule["content"] for rule in retrieved_rules) if retrieved_rules else "No specific cleaning rules matched."

    # Compact audit summary payload for prompt efficiency without losing numbers
    prompt_audit = {
        "row_count": audit["row_count"],
        "column_count": audit["column_count"],
        "columns": audit["columns"],
        "dtypes": audit["dtypes"],
        "missing_counts": {k: v for k, v in audit["missing_counts"].items() if v > 0},
        "missing_percentages": {k: v for k, v in audit["missing_percentages"].items() if v > 0},
        "duplicate_rows": audit["duplicate_rows"],
        "empty_rows": audit["empty_rows"],
        "empty_columns": audit["empty_columns"],
        "constant_columns": audit["constant_columns"],
        "messy_column_names": audit["messy_column_names"],
        "whitespace_issues": audit["whitespace_issues"],
        "inconsistent_casing_columns": audit["inconsistent_casing_columns"],
        "numeric_as_string_columns": audit["numeric_as_string_columns"],
        "date_as_string_columns": audit["date_as_string_columns"],
        "outlier_columns": audit["outlier_columns"],
        "skewed_columns": audit["skewed_columns"],
        "negative_value_columns": audit["negative_value_columns"],
        "invalid_negative_columns": audit["invalid_negative_columns"],
        "sparse_columns": audit["sparse_columns"],
        "identifier_checks": audit["identifier_checks"],
        "binary_checks": audit["binary_checks"],
        "categorical_profiles": audit["categorical_profiles"],
        "high_cardinality_columns": audit["high_cardinality_columns"],
    }

    system_prompt = (
        "You are a senior data engineer and CSV auditor.\n"
        "Use ONLY the exact numbers, column names, and findings from the Deterministic Pandas Audit.\n"
        "Never invent missing-value counts, percentages, or non-existent columns.\n"
        "Distinguish clearly between:\n"
        "- category='data_error' (severity: high/medium/low): missing values, duplicates, invalid negatives, wrong dtypes, whitespace, casing, messy headers.\n"
        "- category='statistical_observation' (severity: info): IQR outliers, skewed distributions.\n"
        "- category='dataset_characteristic' (severity: info): unique identifiers, valid binary/categorical columns, high-cardinality text, naturally sparse columns.\n"
        "Explain WHY each issue was detected and cite the matching RULE-XXX from the Retrieved Cleaning Rules.\n"
        "Do NOT suggest dropping rows or columns blindly when imputation or presence flags preserve data safely."
    )

    user_prompt = (
        f"### Deterministic Pandas Audit (Source of Truth)\n{json.dumps(prompt_audit, indent=2)}\n\n"
        f"### Sample Rows (first 5)\n{json.dumps(sample_rows, indent=2, default=str)}\n\n"
        f"### Retrieved Cleaning Rules (RAG)\n{rules_text}"
    )

    report_model = _invoke_gemini_structured(llm, system_prompt=system_prompt, user_prompt=user_prompt)
    return _reconcile_with_deterministic_findings(report_model, audit=audit, df=df)


def _format_markdown_report(
    summary: str, issues: list[dict[str, Any]], full_script: str
) -> str:
    """Render a clean Markdown report from structured audit results."""
    lines = ["## Audit Summary", summary, ""]
    if not issues:
        lines.append("No data errors detected.")
    else:
        lines.append("## Findings & Pandas Recommendations")
        for idx, issue in enumerate(issues, start=1):
            col_label = f" (`{issue['column']}`)" if issue.get("column") else ""
            rule_label = f" [{issue['rule_applied']}]" if issue.get("rule_applied") else ""
            lines.append(
                f"### {idx}. {issue.get('title', 'Issue')}{col_label} — "
                f"{str(issue.get('severity', 'medium')).upper()}{rule_label}"
            )
            if issue.get("why_detected"):
                lines.append(f"**Why detected:** {issue['why_detected']}")
            lines.append(issue.get("description", ""))
            cmd = issue.get("pandas_command", "")
            if cmd:
                lines.append(f"```python\n{cmd}\n```")
            lines.append("")

    if full_script:
        lines.extend(["## Combined Cleaning Script", f"```python\n{full_script}\n```"])
    return "\n".join(lines).strip()


def audit_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Run full CSV audit: deterministic Pandas scan + RAG rule lookup + validated Gemini report."""
    # Work on a copy so auditing never mutates the caller's DataFrame
    df_copy = df.copy()
    audit_stats = run_deterministic_audit(df_copy)
    rules_path = get_cleaning_rules_path()
    persist_dir = get_chroma_persist_dir()

    retrieved_rules, retrieval_mode = _retrieve_rules_via_rag(
        audit_stats, rules_path=rules_path, persist_dir=persist_dir
    )

    sample_rows = df_copy.head(5).where(pd.notna(df_copy.head(5)), None).to_dict(orient="records")

    ai_mode = "gemini_rag"
    warning: Optional[str] = None
    report_data: Optional[dict[str, Any]] = None

    if is_api_key_configured():
        try:
            report_data = _generate_llm_report(
                audit=audit_stats,
                retrieved_rules=retrieved_rules,
                sample_rows=sample_rows,
                df=df_copy,
            )
        except Exception as exc:
            ai_mode = "deterministic_fallback"
            warning = (
                f"Gemini AI audit failed ({type(exc).__name__}: {exc}); "
                "returned verified deterministic Pandas audit with matched cleaning rules."
            )
    else:
        ai_mode = "deterministic_fallback"
        warning = (
            "GOOGLE_API_KEY is not configured in .env. Returned deterministic Pandas audit "
            "and local rule matches."
        )

    if report_data is None:
        report_data = _build_deterministic_issues(audit_stats, df_copy)

    summary = str(report_data.get("summary", ""))
    validated_issues = [
        AuditIssue.model_validate(item).model_dump()
        for item in report_data.get("issues", [])
    ]
    full_script = str(report_data.get("full_cleaning_script", ""))
    report_markdown = _format_markdown_report(summary, validated_issues, full_script)

    return {
        "audit_stats": audit_stats,
        "retrieved_rules": retrieved_rules,
        "retrieval_mode": retrieval_mode,
        "ai_mode": ai_mode,
        "warning": warning,
        "summary": summary,
        "issues": validated_issues,
        "full_cleaning_script": full_script,
        "report_markdown": report_markdown,
    }
