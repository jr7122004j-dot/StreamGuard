"""Delayed chargeback labeling utility for simulating ground-truth feedback."""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from streamguard.config import get_settings
from streamguard.storage.db import PostgresTransactionRepository, TransactionRepository

logger = logging.getLogger(__name__)


def _load_csv_labels(csv_path: Path | None) -> pd.Series | None:
    if csv_path is None or not csv_path.exists():
        return None
    df = pd.read_csv(csv_path, usecols=["Class"])
    return df["Class"]


def label_unlabeled_transactions(
    repository: TransactionRepository,
    min_age_seconds: int = 60,
    csv_path: Path | None = None,
    fraud_threshold: float = 0.75,
) -> int:
    """Attach ground-truth labels to unlabeled transactions older than min_age_seconds."""
    csv_labels = _load_csv_labels(csv_path)
    cutoff = datetime.now(UTC) - timedelta(seconds=min_age_seconds)
    labeled_count = 0

    for row in repository.get_transactions():
        if row.get("actual_label") is not None:
            continue

        created_at = row.get("created_at")
        if isinstance(created_at, datetime):
            row_ts = created_at if created_at.tzinfo else created_at.replace(tzinfo=UTC)
            if row_ts > cutoff:
                continue

        tx_id = str(row["transaction_id"])
        label: int | None = None

        if csv_labels is not None:
            try:
                idx = int(float(tx_id))
                if 0 <= idx < len(csv_labels):
                    label = int(csv_labels.iloc[idx])
            except ValueError:
                label = None

        if label is None:
            prob = float(row.get("probability", 0.0))
            label = 1 if prob >= fraud_threshold else 0

        if repository.update_label(tx_id, label):
            labeled_count += 1

    return labeled_count


def main() -> None:
    """CLI entrypoint for simulated delayed chargeback labeling."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Attach delayed ground-truth labels.")
    parser.add_argument("--csv-path", type=Path, default=None, help="Optional creditcard.csv path")
    parser.add_argument(
        "--min-age",
        type=int,
        default=60,
        help="Only label transactions older than this many seconds",
    )
    args = parser.parse_args()

    cfg = get_settings()
    repo = PostgresTransactionRepository(cfg)
    try:
        count = label_unlabeled_transactions(
            repository=repo,
            min_age_seconds=args.min_age,
            csv_path=args.csv_path,
            fraud_threshold=cfg.fraud_threshold,
        )
        logger.info("Labeled %d transactions.", count)
    finally:
        repo.close()


if __name__ == "__main__":
    main()
