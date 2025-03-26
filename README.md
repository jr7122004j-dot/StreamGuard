# StreamGuard

**Event-driven transaction risk scoring and automated MLOps pipeline** powered by Apache Kafka (Redpanda), XGBoost, FastAPI, PostgreSQL, MLflow, Streamlit, and Docker.

## Architecture

1. **Stream Ingestion (`streamguard.streaming.producer`)** — Streams transaction events into Kafka/Redpanda (`transactions.raw`) from CSV datasets or synthetic imbalanced distributions.
2. **Real-Time Scoring Worker (`streamguard.streaming.consumer`)** — Consumes events asynchronously, scores transactions in milliseconds with XGBoost, persists predictions to PostgreSQL, and periodically triggers automated retraining.
3. **Automated MLOps & Hot-Swapping (`streamguard.ml`)** — Trains class-imbalance-aware XGBoost models (`scale_pos_weight`, `aucpr`), logs metrics/artifacts to MLflow, promotes models to `Production`, and atomically hot-swaps the live booster with zero downtime.
4. **Risk Scoring & Lifecycle API (`streamguard.api`)** — FastAPI service exposing `/health`, `/score`, `/feedback`, `/retrain`, and `/reload`.
5. **Live Monitoring UI (`streamguard.dashboard`)** — Streamlit + Plotly dashboard for real-time throughput, risk tier distribution, and inference latency tracking.

## Quickstart (Docker Compose)

```bash
cp .env.example .env
docker compose up --build -d
```

- **FastAPI Docs:** `http://localhost:8000/docs`
- **MLflow UI:** `http://localhost:5001`
- **Streamlit Dashboard:** `http://localhost:8501`

To start streaming sample transactions into Kafka:

```bash
python -m streamguard.streaming.producer
```

## Local Development & Testing

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

ruff check src test
mypy src
pytest --cov=streamguard
```
