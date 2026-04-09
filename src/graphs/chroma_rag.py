from typing import TypedDict

from langchain_core.documents import Document

from src.llms import gel_llm
from src.storage import ChromaRetrieval
from src.utils.config import config
from src.utils.logger import logger


class ChromaRAGState(TypedDict):
    prompt: str
    documents: list[Document]
    graded_documents: list[Document]
    response: str
    llm_type: str


def manager_agent(state: ChromaRAGState) -> dict:
    logger.info("Manager agent: Coordinating retrieval and grading")
    return {"llm_type": state.get("llm_type", "ollama")}


def retrieval_agent(state: ChromaRAGState) -> dict:
    logger.info("Retrieval agent: Fetching relevant documents")
    retrieval = ChromaRetrieval()
    documents = retrieval.retrieve(state["prompt"])
    return {"documents": documents}


def grading_agent(state: ChromaRAGState) -> dict:
    logger.info("Grading agent: Evaluating document relevance")
    llm = get_llm(state.get("llm_type", "ollama"), config)

    grade_prompt = f"""Grade the following documents for relevance to the question: "{state["prompt"]}"

Documents:
{chr(10).join([f"{i + 1}. {doc.page_content[:200]}..." for i, doc in enumerate(state["documents"])])}

Rate each document as RELEVANT or NOT_RELEVANT. Consider if the document contains information that helps answer the question.
"""

    grade_response = llm.generate_response(grade_prompt)
    logger.debug(f"Grading response: {grade_response}")

    graded = [
        doc
        for doc in state["documents"]
        if "RELEVANT" in grade_response.upper()
        or doc.page_content[:100] in grade_response.upper()
    ]

    if not graded:
        graded = state["documents"][:3]
        logger.info("Using top 3 documents as no clear relevance grading found")

    return {"graded_documents": graded}


def response_agent(state: ChromaRAGState) -> dict:
    logger.info("Response agent: Generating final response")
    llm = get_llm(state.get("llm_type", "ollama"), config)
    llm.sources(state["graded_documents"])

    response = llm.generate_response(state["prompt"])
    return {"response": response}


def build_chroma_rag_graph():
    from langgraph.graph import StateGraph, END

    workflow = StateGraph(ChromaRAGState)

    workflow.add_node("manager", manager_agent)
    workflow.add_node("retrieval", retrieval_agent)
    workflow.add_node("grading", grading_agent)
    workflow.add_node("response", response_agent)

    workflow.set_entry_point("manager")
    workflow.add_edge("manager", "retrieval")
    workflow.add_edge("retrieval", "grading")
    workflow.add_edge("grading", "response")
    workflow.add_edge("response", END)

    return workflow.compile()


def run_chroma_rag(prompt: str, llm_type: str = "ollama") -> str:
    graph = build_chroma_rag_graph()
    initial_state = ChromaRAGState(
        prompt=prompt,
        documents=[],
        graded_documents=[],
        response="",
        llm_type=llm_type,
    )
    result = graph.invoke(initial_state)
    return result["response"]
