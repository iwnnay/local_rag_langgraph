from src.utils.config import Config


def create_llm(config: Config):
    if config.llm_provider == "openai":
        from src.llms.openai_llm import OpenAILLM
        return OpenAILLM(config)
    elif config.llm_provider == "gemini":
        from src.llms.gemini_llm import GeminiLLM
        return GeminiLLM(config)
    else:
        from src.llms.ollama_llm import OllamaLLM
        return OllamaLLM(config)
