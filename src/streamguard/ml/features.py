"""Feature extraction and training-frame preparation utilities."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import pandas as pd

from streamguard.schemas import DEFAULT_FEATURE_COLUMNS, TransactionEvent


def extract_feature_dataframe(
    events: Sequence[TransactionEvent],
    feature_columns: tuple[str, ...] = DEFAULT_FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Convert a sequence of TransactionEvent objects into an ordered DataFrame."""
    rows = [event.to_feature_row(feature_columns) for event in events]
    return pd.DataFrame(rows, columns=list(feature_columns))


def prepare_training_frame(
    records: Sequence[dict[str, Any]],
    feature_columns: tuple[str, ...] = DEFAULT_FEATURE_COLUMNS,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build (X, y) from stored labeled transaction records."""
    if not records:
        raise ValueError("No labeled transactions available for training.")

    feature_rows: list[dict[str, float]] = []
    labels: list[int] = []

    for record in records:
        label = record.get("actual_label")
        if label is None:
            continue

        raw_payload = record.get("payload", {})
        payload = json.loads(raw_payload) if isinstance(raw_payload, str) else dict(raw_payload)

        feature_rows.append({col: float(payload.get(col, 0.0)) for col in feature_columns})
        labels.append(int(label))

    if not feature_rows:
        raise ValueError("No labeled transactions available for training.")

    x_frame = pd.DataFrame(feature_rows, columns=list(feature_columns))
    y_series = pd.Series(labels, name="actual_label", dtype="int64")

    if y_series.nunique() < 2:
        raise ValueError("Training requires at least one positive and one negative label.")

    return x_frame, y_series
