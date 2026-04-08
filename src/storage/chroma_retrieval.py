from typing import List

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from src.utils.config import Config

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "rag_documents"


class ChromaRetrieval:
    def __init__(self, config: Config):
        embeddings = OllamaEmbeddings(
            model=config.embedding_model,
            base_url=config.ollama_base_url,
        )
        self._store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR,
        )

    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        return self._store.similarity_search(query, k=k)
