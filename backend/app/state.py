"""In-memory active dataset session state."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from typing import Optional

import pandas as pd


@dataclass
class DatasetSession:
    """Active uploaded CSV DataFrame and associated metadata."""

    df: pd.DataFrame
    filename: str
    uploaded_at: str


_lock = Lock()
_active_session: Optional[DatasetSession] = None


def set_active_dataframe(df: pd.DataFrame, filename: str) -> DatasetSession:
    """Store the latest uploaded DataFrame in memory."""
    global _active_session
    session = DatasetSession(
        df=df.copy(),
        filename=filename,
        uploaded_at=datetime.now(timezone.utc).isoformat(),
    )
    with _lock:
        _active_session = session
    return session


def get_active_session() -> Optional[DatasetSession]:
    """Return the active DatasetSession if one has been uploaded."""
    with _lock:
        if _active_session is None:
            return None
        return DatasetSession(
            df=_active_session.df.copy(),
            filename=_active_session.filename,
            uploaded_at=_active_session.uploaded_at,
        )


def clear_active_session() -> None:
    """Clear the active DataFrame from memory."""
    global _active_session
    with _lock:
        _active_session = None
