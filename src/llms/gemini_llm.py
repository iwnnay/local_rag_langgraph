from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.utils.config import Config


class GeminiLLM:
    def __init__(self, config: Config):
        self._model = ChatGoogleGenerativeAI(
            model=config.llm_model or "gemini-2.0-flash",
            google_api_key=config.api_key,
        )
        self._documents: Optional[List[Document]] = None

    def sources(self, documents: List[Document]) -> None:
        self._documents = documents

    def generate_response(self, prompt: str) -> str:
        messages = []

        if self._documents:
            context = "\n\n".join(doc.page_content for doc in self._documents)
            messages.append(
                SystemMessage(
                    content=f"Answer using the following context:\n\n{context}"
                )
            )

        messages.append(HumanMessage(content=prompt))
        response = self._model.invoke(messages)
        return response.content
