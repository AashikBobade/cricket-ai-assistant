from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Cricket AI Chatbot"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    log_level: str = "INFO"

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3.5:4b"
    embedding_model: str = "nomic-embed-text:v1.5"
    embedding_dim: int = 768
    llm_num_ctx: int = 4096
    llm_num_predict: int = 512
    llm_temperature: float = 0.1
    llm_keep_alive: str = "5m"
    embedding_keep_alive: str = "30s"
    ollama_request_timeout: int = 240
    llm_think_quick: bool = False
    llm_think_deep: bool = False
    llm_tool_planner_enabled: bool = True
    llm_tool_planner_timeout_seconds: int = 40
    llm_tool_planner_max_schema_chars: int = 4_500

    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "knowledge_chunks"

    data_dir: Path = PROJECT_ROOT / "data"
    log_dir: Path = PROJECT_ROOT / "logs"
    max_upload_mb: int = 200

    chunk_words: int = 450
    chunk_overlap_words: int = 70
    # Character limits are a hard guardrail for tables, contents pages and other
    # extracted text with few spaces.  Word limits alone let those blocks produce
    # multi-thousand-character embeddings and poor retrieval.
    chunk_max_chars: int = 2600
    chunk_overlap_chars: int = 240
    retrieval_top_k: int = 8
    retrieval_dense_candidates: int = 24
    retrieval_keyword_candidates: int = 24
    rag_min_score: float = 0.075

    sql_max_rows: int = 200
    sql_timeout_seconds: int = 20
    duckdb_memory_limit: str = "2GB"
    duckdb_threads: int = 4
    sql_retry_once: bool = True

    max_history_messages: int = 16
    max_history_chars: int = 4000
    deep_max_tasks: int = 3

    @property
    def metadata_db(self) -> Path:
        return self.data_dir / "metadata.sqlite3"

    @property
    def cricket_db(self) -> Path:
        return self.data_dir / "cricket" / "cricket_catalog.duckdb"

    @property
    def legacy_db(self) -> Path:
        return self.data_dir / "workspaces" / "cricket" / "duckdb" / "catalog.duckdb"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cricket_db.parent.mkdir(parents=True, exist_ok=True)
        workspace_root = self.data_dir / "workspaces" / "cricket"
        for directory in ("originals", "extracted", "duckdb"):
            (workspace_root / directory).mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
