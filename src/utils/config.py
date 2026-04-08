import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    def __init__(self):
        self.env = os.getenv("ENV", "development")
        self.api_key = os.getenv("API_KEY", "")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "mxbai-embed-large")
        self.debug = os.getenv("DEBUG", "false").lower() == "true"
        self.log_file = os.getenv("LOG_FILE", "app.log")
        self.llm_model = os.getenv("LLM_MODEL", "")
        self.llm_image_model = os.getenv("LLM_IMAGE_MODEL", "")
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.llm_provider = os.getenv("LLM_PROVIDER", "ollama")
