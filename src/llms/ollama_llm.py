from langchain_ollama import ChatOllama

from src.llms.base import BaseLLM
from src.utils.config import Config
from src.utils.logger import logger


class OllamaLLM(BaseLLM):
    def __init__(self, config: Config):
        super().__init__(config)
        logger.info(f"Initializing OllamaLLM with model: {config.llm_model}")
        self.llm = ChatOllama(
            model=config.llm_model,
            base_url=config.ollama_base_url,
            temperature=0,
        )

    def generate_response(self, prompt: str) -> str:
        logger.debug(f"Generating response with prompt: {prompt[:100]}...")

        if self._sources:
            context = "\n\n".join([doc.page_content for doc in self._sources])
            full_prompt = f"Context:\n{context}\n\nQuestion: {prompt}\n\nAnswer based on the context provided."
        else:
            full_prompt = prompt

        response = self.llm.invoke(full_prompt)
        return response.content if hasattr(response, "content") else str(response)
