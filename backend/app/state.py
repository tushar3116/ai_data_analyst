"""In-memory active dataset session state."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from typing import Optional

import pandas as pd


@dataclass
class DatasetSession:
    """Active uploaded CSV DataFrame, metadata, and recent conversation history."""

    df: pd.DataFrame
    filename: str
    uploaded_at: str
    chat_history: list[dict[str, str]] = field(default_factory=list)


_lock = Lock()
_active_session: Optional[DatasetSession] = None


def set_active_dataframe(df: pd.DataFrame, filename: str) -> DatasetSession:
    """Store the latest uploaded DataFrame in memory and reset chat history."""
    global _active_session
    session = DatasetSession(
        df=df.copy(),
        filename=filename,
        uploaded_at=datetime.now(timezone.utc).isoformat(),
        chat_history=[],
    )
    with _lock:
        _active_session = session
    return session


def get_active_session() -> Optional[DatasetSession]:
    """Return a safe copy of the active DatasetSession if one has been uploaded."""
    with _lock:
        if _active_session is None:
            return None
        return DatasetSession(
            df=_active_session.df.copy(),
            filename=_active_session.filename,
            uploaded_at=_active_session.uploaded_at,
            chat_history=list(_active_session.chat_history),
        )


def append_chat_turn(question: str, answer: str, max_turns: int = 12) -> None:
    """Append a user/assistant exchange to the active session history."""
    with _lock:
        if _active_session is None:
            return
        _active_session.chat_history.append({"role": "user", "content": question})
        _active_session.chat_history.append({"role": "assistant", "content": answer})
        if len(_active_session.chat_history) > max_turns:
            _active_session.chat_history = _active_session.chat_history[-max_turns:]


def clear_active_session() -> None:
    """Clear the active DataFrame from memory."""
    global _active_session
    with _lock:
        _active_session = None
