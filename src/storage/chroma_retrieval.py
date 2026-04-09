from typing import List

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from src.utils.config import config
from src.utils.logger import logger


class ChromaRetrieval:
    def __init__(self):
        self.embedding_model = OllamaEmbeddings(
            model=config.embedding_model,
            base_url=config.ollama_base_url,
        )
        self.client = chromadb.PersistentClient(
            path=str(config.chroma_db_path),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection_name = "documents"

    def _get_vectorstore(self) -> Chroma:
        return Chroma(
            client=self.client,
            collection_name=self.collection_name,
            embedding_function=self.embedding_model,
        )

    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        logger.debug(f"Retrieving documents for query: {query[:100]}...")
        vectorstore = self._get_vectorstore()
        results = vectorstore.similarity_search(query=query, k=k)
        logger.info(f"Retrieved {len(results)} documents")
        return results
