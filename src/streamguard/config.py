"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for all StreamGuard services."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PostgreSQL
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "streamguard"
    postgres_user: str = "postgres"
    postgres_password: str = "postgres"

    # Kafka / Redpanda
    kafka_bootstrap_servers: str = "localhost:29092"
    kafka_topic_transactions: str = "transactions.raw"
    kafka_group_id: str = "streamguard-scorer"

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5001"
    mlflow_experiment: str = "streamguard-risk-scoring"
    mlflow_model_name: str = "streamguard-xgb"

    # Pipeline & Retraining
    retrain_min_labels: int = 500
    retrain_interval_seconds: int = 600
    fraud_threshold: float = 0.5
    data_dir: Path = Path("data")
    api_port: int = 8000

    @property
    def postgres_dsn(self) -> str:
        """Build a PostgreSQL connection URI."""
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def fallback_model_path(self) -> Path:
        """Path to the local fallback XGBoost model artifact."""
        return self.data_dir / "models" / "latest_model.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
