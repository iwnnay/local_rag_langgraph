from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

import os


class Config:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.env = os.getenv("ENV", "development")
        self.api_key = os.getenv("API_KEY", "")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "mxbai-embed-large")
        self.debug = os.getenv("DEBUG", "false").lower() == "true"
        self.log_file = os.getenv("LOG_FILE", "app.log")
        self.llm_model = os.getenv("LLM_MODEL", "llama3.2")
        self.llm_image_model = os.getenv("LLM_IMAGE_MODEL", "llama3.2")
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.chroma_db_path = Path("chroma_db").absolute()

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


config = Config()
