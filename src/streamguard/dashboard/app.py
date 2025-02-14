"""Streamlit live monitoring dashboard for StreamGuard."""

from __future__ import annotations

import time

import pandas as pd
import plotly.express as px
import streamlit as st

from streamguard.config import get_settings
from streamguard.storage.db import PostgresTransactionRepository, TransactionRepository


def load_transactions_frame(repository: TransactionRepository, limit: int = 1000) -> pd.DataFrame:
    """Fetch recent transactions and normalize timestamps for display."""
    rows = repository.get_transactions(limit=limit)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    if "created_at" in frame.columns:
        frame["created_at"] = pd.to_datetime(frame["created_at"])
    return frame


def compute_dashboard_metrics(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute summary KPI metrics including throughput (tx/s) from scored rows."""
    if df.empty:
        return {
            "total": 0,
            "flagged": 0,
            "fraud_rate": 0.0,
            "avg_prob": 0.0,
            "avg_latency": 0.0,
            "tps": 0.0,
        }

    total = len(df)
    flagged = int((df["prediction"] == 1).sum())
    fraud_rate = (flagged / total) * 100.0
    avg_prob = float(df["probability"].mean())
    avg_latency = float(df["processing_time_ms"].mean())

    tps = 0.0
    if "created_at" in df.columns and total > 1:
        ordered = df["created_at"].sort_values()
        span_seconds = float((ordered.iloc[-1] - ordered.iloc[0]).total_seconds())
        if span_seconds > 0:
            tps = (total - 1) / span_seconds

    return {
        "total": total,
        "flagged": flagged,
        "fraud_rate": fraud_rate,
        "avg_prob": avg_prob,
        "avg_latency": avg_latency,
        "tps": tps,
    }


def main() -> None:
    """Render the StreamGuard Streamlit monitoring UI."""
    st.set_page_config(page_title="StreamGuard Risk Monitor", layout="wide")
    st.title("StreamGuard — Real-Time Transaction Risk Monitor")

    if "sg_repo" not in st.session_state:
        st.session_state.sg_repo = PostgresTransactionRepository(get_settings())

    repo: TransactionRepository = st.session_state.sg_repo

    auto_refresh = st.sidebar.checkbox("Auto Refresh", value=True)
    refresh_interval = st.sidebar.slider("Refresh Interval (seconds)", 1, 10, 2)
    if st.sidebar.button("Clear Scored History"):
        repo.clear_transactions()
        st.sidebar.success("Cleared transaction history.")

    df = load_transactions_frame(repo)
    if df.empty:
        st.info("Waiting for scored transactions from Kafka or FastAPI...")
    else:
        metrics = compute_dashboard_metrics(df)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Transactions Scored", f"{metrics['total']:,}")
        c2.metric(
            "Flagged High-Risk",
            f"{metrics['flagged']:,}",
            delta=f"{metrics['fraud_rate']:.2f}%",
        )
        c3.metric("Avg Risk Probability", f"{metrics['avg_prob']:.3f}")
        c4.metric("Throughput", f"{metrics['tps']:.2f} tx/s")
        c5.metric("Avg Inference Latency", f"{metrics['avg_latency']:.2f} ms")

        left, right = st.columns(2)
        with left:
            counts = df["prediction"].value_counts()
            pie = px.pie(
                values=counts.values,
                names=["Legitimate" if idx == 0 else "Flagged" for idx in counts.index],
                title="Risk Classification Split",
            )
            st.plotly_chart(pie, use_container_width=True)

        with right:
            if "created_at" in df.columns and not df["created_at"].isna().all():
                timeline = (
                    df.assign(bucket=df["created_at"].dt.floor("min"))
                    .groupby(["bucket", "prediction"])
                    .size()
                    .reset_index(name="count")
                )
                timeline["label"] = timeline["prediction"].map({0: "Legitimate", 1: "Flagged"})
                line = px.line(
                    timeline,
                    x="bucket",
                    y="count",
                    color="label",
                    title="Transaction Volume Over Time",
                )
                st.plotly_chart(line, use_container_width=True)

        hist = px.histogram(
            df,
            x="probability",
            color="prediction",
            nbins=40,
            title="Risk Probability Distribution",
        )
        st.plotly_chart(hist, use_container_width=True)

        display_cols = [
            col
            for col in (
                "transaction_id",
                "created_at",
                "prediction",
                "probability",
                "processing_time_ms",
                "model_version",
                "actual_label",
            )
            if col in df.columns
        ]
        st.dataframe(df[display_cols].head(100), use_container_width=True, hide_index=True)

    if auto_refresh:
        time.sleep(refresh_interval)
        st.rerun()


if __name__ == "__main__":
    main()
