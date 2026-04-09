from pathlib import Path

from src.ingestion.base import BaseIngestion


class TextIngestion(BaseIngestion):
    def _load_content(self, resource_path: str) -> str:
        path = Path(resource_path)
        return path.read_text(encoding="utf-8")
