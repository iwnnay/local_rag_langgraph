"""
Ingest a document into ChromaDB.

Usage:
    uv run scripts/parse.py <file_path_or_url>

Supports:
    - PDF files (.pdf)
    - Text files (.txt)
    - Web pages (http:// or https://)
"""
import sys

from src.utils.config import Config
from src.utils.logger import get_logger
from src.storage.chroma_insertion import ChromaInsertion


def main():
    if len(sys.argv) != 2:
        print("Usage: uv run scripts/parse.py <file_path_or_url>")
        sys.exit(1)

    resource = sys.argv[1]
    config = Config()
    logger = get_logger("parse", config)

    logger.info(f"Ingesting: {resource}")

    if resource.startswith("http://") or resource.startswith("https://"):
        from src.ingestion.web_ingestion import WebIngestion
        ingester = WebIngestion()
    elif resource.endswith(".pdf"):
        from src.ingestion.pdf_ingestion import PDFIngestion
        ingester = PDFIngestion()
    elif resource.endswith(".txt"):
        from src.ingestion.text_ingestion import TextIngestion
        ingester = TextIngestion()
    else:
        print(f"Unsupported resource type: {resource}")
        print("Supported: .pdf, .txt, http://, https://")
        sys.exit(1)

    chunks = ingester.chunks_from_resource(resource)
    logger.info(f"Created {len(chunks)} chunks")

    insertion = ChromaInsertion(config)
    insertion.insert(chunks)

    logger.info("Ingestion complete")
    print(f"Ingested {len(chunks)} chunks from: {resource}")


if __name__ == "__main__":
    main()
