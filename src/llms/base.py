from abc import ABC, abstractmethod
from typing import List, Optional

from langchain_core.documents import Document

from src.utils.config import Config


class BaseLLM(ABC):
    def __init__(self, config: Config):
        self.config = config
        self._sources: Optional[List[Document]] = None

    @abstractmethod
    def generate_response(self, prompt: str) -> str:
        pass

    def sources(
        self, documents: Optional[List[Document]] = None
    ) -> Optional[List[Document]]:
        if documents is not None:
            self._sources = documents
        return self._sources
