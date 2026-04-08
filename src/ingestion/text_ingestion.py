from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


CHUNK_SIZE = 10000
CHUNK_OVERLAP = 500  # 5% of 10,000


class TextIngestion:
    def __init__(self):
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

    def chunks_from_resource(self, resource_path: str) -> List[Document]:
        with open(resource_path, "r", encoding="utf-8") as f:
            text = f.read()

        doc = Document(page_content=text, metadata={"source": resource_path})
        return self._splitter.split_documents([doc])
