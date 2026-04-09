from src.ingestion.pdf_ingestion import PDFIngestion
from src.ingestion.text_ingestion import TextIngestion
from src.ingestion.web_ingestion import WebIngestion


def get_ingestion(resource_path: str) -> PDFIngestion | TextIngestion | WebIngestion:
    if resource_path.startswith("http://") or resource_path.startswith("https://"):
        return WebIngestion()
    elif resource_path.endswith(".pdf"):
        return PDFIngestion()
    elif resource_path.endswith(".txt"):
        return TextIngestion()
    else:
        raise ValueError(f"Unsupported resource type: {resource_path}")
