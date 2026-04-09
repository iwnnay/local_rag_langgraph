import argparse

from src.ingestion import get_ingestion
from src.storage import ChromaInsertion
from src.utils.logger import logger


def main():
    parser = argparse.ArgumentParser(
        description="Parse and ingest documents into ChromaDB"
    )
    parser.add_argument("resource_path", help="Path to the resource (file or URL)")
    args = parser.parse_args()

    logger.info(f"Starting ingestion for: {args.resource_path}")

    ingestion = get_ingestion(args.resource_path)
    chunks = ingestion.chunks_from_resource(args.resource_path)
    logger.info(f"Created {len(chunks)} chunks from resource")

    storage = ChromaInsertion()
    storage.insert_documents(chunks)
    logger.info("Ingestion completed successfully")


if __name__ == "__main__":
    main()
