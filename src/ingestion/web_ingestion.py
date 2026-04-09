from langchain_community.document_loaders import WebBaseLoader
from requests.exceptions import RequestException

from src.ingestion.base import BaseIngestion
from src.utils.logger import logger


class WebIngestion(BaseIngestion):
    def _load_content(self, resource_path: str) -> str:
        logger.info(f"Loading web content from: {resource_path}")
        loader = WebBaseLoader(resource_path)
        try:
            docs = loader.load()
        except RequestException as e:
            return f"Error {e.response.status_code if e.response else 'unknown'}: Failed to load web content"
        if docs:
            logger.info(f"Loaded documents from web resource {docs}")
            return docs[0].page_content
        return ""
