from typing import List

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from src.utils.config import config
from src.utils.logger import logger


class ChromaInsertion:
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
        self._ensure_collection()

    def _ensure_collection(self):
        try:
            self.client.get_collection(name=self.collection_name)
        except Exception:
            self.client.create_collection(name=self.collection_name)
            logger.info(f"Created new collection: {self.collection_name}")

    def _get_vectorstore(self) -> Chroma:
        return Chroma(
            client=self.client,
            collection_name=self.collection_name,
            embedding_function=self.embedding_model,
        )

    def insert_documents(self, chunks, batch_size: int = 100):
        vectorstore = self._get_vectorstore()
        texts = [chunk.page_content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        ids = [f"doc_{i}_{hash(chunk.page_content)}" for i, chunk in enumerate(chunks)]

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_metadatas = metadatas[i : i + batch_size]
            batch_ids = ids[i : i + batch_size]
            vectorstore.add_texts(
                texts=batch_texts, metadatas=batch_metadatas, ids=batch_ids
            )
            logger.info(f"Inserted batch of {len(batch_texts)} chunks")

        logger.info(f"Total chunks inserted: {len(texts)}")
