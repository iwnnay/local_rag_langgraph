from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


CHUNK_SIZE = 10000
CHUNK_OVERLAP = 500  # 5% of 10,000


class PDFIngestion:
    def __init__(self):
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

    def chunks_from_resource(self, resource_path: str) -> List[Document]:
        loader = PyPDFLoader(resource_path)
        pages = loader.load()
        return self._splitter.split_documents(pages)
