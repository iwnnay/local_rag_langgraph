from src.llms import get_llm
from src.storage import ChromaRetrieval
from src.utils.config import config
from src.utils.logger import logger


def generate_response(prompt: str, llm_type: str = "ollama") -> str:
    logger.info(f"Generating response using {llm_type} LLM")

    retrieval = ChromaRetrieval()
    documents = retrieval.retrieve(prompt)
    logger.info(f"Retrieved {len(documents)} documents")

    llm = get_llm(llm_type, config)
    llm.sources(documents)

    response = llm.generate_response(prompt)
    return response


def generate_response_without_rag(prompt: str, llm_type: str = "ollama") -> str:
    logger.info(f"Generating response (no RAG) using {llm_type} LLM")

    llm = get_llm(llm_type, config)
    response = llm.generate_response(prompt)
    return response
