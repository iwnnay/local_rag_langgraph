from abc import ABC, abstractmethod
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class BaseIngestion(ABC):
    def __init__(self, chunk_size: int = 10000, chunk_overlap: float = 0.05):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=int(chunk_size * chunk_overlap),
            length_function=len,
        )

    @abstractmethod
    def _load_content(self, resource_path: str) -> str:
        pass

    def chunks_from_resource(self, resource_path: str) -> List[Document]:
        content = self._load_content(resource_path)
        docs = [Document(page_content=content, metadata={"source": resource_path})]
        chunks = self.text_splitter.split_documents(docs)
        return chunks
