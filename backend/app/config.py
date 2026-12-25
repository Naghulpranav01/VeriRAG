from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_eval_model: str = "llama-3.1-8b-instant"

    database_url: str = "postgresql+asyncpg://raguser:ragpassword@localhost:5432/ragdb"

    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384

    default_chunk_size: int = 512
    default_chunk_overlap: int = 64
    default_cache_threshold: float = 0.92
    default_latency_budget_ms: int = 1500
    default_top_k: int = 5
    default_rrf_k: int = 60


settings = Settings()
