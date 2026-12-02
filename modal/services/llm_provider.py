"""LLM and embedding model initialization loaded from root .env."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"

# Load shared root .env file once on import
load_dotenv(dotenv_path=ENV_PATH)

PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "YOUR_GEMINI_API_KEY_HERE"}


def resolve_project_path(raw_path: str, default_relative: str) -> Path:
    """Resolve a path from .env relative to the project root if not absolute."""
    value = (raw_path or default_relative).strip()
    path = Path(value)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return path


def get_google_api_key() -> str:
    """Return the configured Google API key from environment."""
    load_dotenv(dotenv_path=ENV_PATH)
    return os.getenv("GOOGLE_API_KEY", "").strip()


def is_api_key_configured() -> bool:
    """Return True if a non-placeholder GOOGLE_API_KEY is configured."""
    return get_google_api_key() not in PLACEHOLDER_KEYS


def require_google_api_key() -> str:
    """Return GOOGLE_API_KEY or raise a clear error if unconfigured."""
    api_key = get_google_api_key()
    if api_key in PLACEHOLDER_KEYS:
        raise ValueError(
            "GOOGLE_API_KEY is not configured. Please set a valid Gemini API key in the root .env file."
        )
    return api_key


def get_gemini_model_name() -> str:
    """Return configured Gemini chat model name."""
    return os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"


def get_embedding_model_name() -> str:
    """Return configured Gemini embedding model name."""
    return (
        os.getenv("EMBEDDING_MODEL", "models/embedding-001").strip()
        or "models/embedding-001"
    )


def get_chroma_persist_dir() -> Path:
    """Return resolved path to ChromaDB persistence directory."""
    return resolve_project_path(
        os.getenv("CHROMA_PERSIST_DIR", "./modal/chroma_db"),
        "./modal/chroma_db",
    )


def get_cleaning_rules_path() -> Path:
    """Return resolved path to cleaning_rules.txt."""
    return resolve_project_path(
        os.getenv("CLEANING_RULES_PATH", "./modal/knowledge/cleaning_rules.txt"),
        "./modal/knowledge/cleaning_rules.txt",
    )


def get_llm(temperature: float = 0.1, model: Optional[str] = None) -> ChatGoogleGenerativeAI:
    """Initialize and return the ChatGoogleGenerativeAI model."""
    api_key = require_google_api_key()
    model_name = model or get_gemini_model_name()
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=temperature,
    )


def get_embeddings(model: Optional[str] = None) -> GoogleGenerativeAIEmbeddings:
    """Initialize and return the GoogleGenerativeAIEmbeddings model."""
    api_key = require_google_api_key()
    model_name = model or get_embedding_model_name()
    return GoogleGenerativeAIEmbeddings(
        model=model_name,
        google_api_key=api_key,
    )
