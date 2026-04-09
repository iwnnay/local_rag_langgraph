from src.llms.base import BaseLLM
from src.llms.gemini_llm import GeminiLLM
from src.llms.ollama_llm import OllamaLLM
from src.llms.openai_llm import OpenAILLM
from src.utils.config import Config


def get_llm(llm_type: str, config: Config) -> BaseLLM:
    llms = {
        "ollama": OllamaLLM,
        "openai": OpenAILLM,
        "gemini": GeminiLLM,
    }

    llm_class = llms.get(llm_type.lower())
    if llm_class is None:
        raise ValueError(
            f"Unknown LLM type: {llm_type}. Available: {list(llms.keys())}"
        )

    return llm_class(config)
