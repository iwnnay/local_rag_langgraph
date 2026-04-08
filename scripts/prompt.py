"""
Query the RAG system with a prompt.

Usage:
    uv run scripts/prompt.py "<your question>"
    uv run scripts/prompt.py "<your question>" --general   # skip RAG, use LLM directly
"""
import sys

from src.utils.config import Config
from src.utils.logger import get_logger
from src.llms import create_llm


def main():
    if len(sys.argv) < 2:
        print('Usage: uv run scripts/prompt.py "<your question>" [--general]')
        sys.exit(1)

    prompt = sys.argv[1]
    use_general = "--general" in sys.argv

    config = Config()
    logger = get_logger("prompt", config)
    llm = create_llm(config)

    logger.info(f"Prompt: {prompt}")
    logger.info(f"Mode: {'general' if use_general else 'chroma_rag'}")

    if use_general:
        from src.graphs.general import run_general
        response = run_general(llm, prompt)
    else:
        from src.storage.chroma_retrieval import ChromaRetrieval
        from src.graphs.chroma_rag import run_chroma_rag
        retriever = ChromaRetrieval(config)
        response = run_chroma_rag(llm, retriever, prompt)

    logger.info("Response generated")
    print(response)


if __name__ == "__main__":
    main()
