from pypdf import PdfReader

from src.ingestion.base import BaseIngestion


class PDFIngestion(BaseIngestion):
    def _load_content(self, resource_path: str) -> str:
        reader = PdfReader(resource_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
