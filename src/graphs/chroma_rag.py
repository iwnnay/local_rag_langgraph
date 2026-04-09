from typing import TypedDict

from langchain_core.documents import Document

from src.llms import get_llm
from src.storage import ChromaRetrieval
from src.utils.config import config
from src.utils.logger import logger


class ChromaRAGState(TypedDict):
    prompt: str
    documents: list[Document]
    summaries: list[str]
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


def summarization_agent(state: ChromaRAGState) -> dict:
    logger.info("Summarization agent: Creating document summaries")
    llm = get_llm(state.get("llm_type", "ollama"), config)


    summaries = []
    for doc in state["documents"]:
        print(doc.page_content)
        summary_prompt = f"""Summarize the following document concisely, preserving all key information that could be relevant to answering questions:

{doc.page_content}

Provide a detailed summary that captures the main points and important details."""
        summary = llm.generate_response(summary_prompt)
        summaries.append(summary)
        logger.debug(f"Created summary for document {len(summaries)}")

    return {"summaries": summaries}


def grading_agent(state: ChromaRAGState) -> dict:
    logger.info("Grading agent: Evaluating document relevance")
    llm = get_llm(state.get("llm_type", "ollama"), config)

    grade_prompt = f"""Grade the following document summaries for relevance to the question: "{state["prompt"]}"

Documents:
{chr(10).join([f"{i + 1}. {summary}" for i, summary in enumerate(state["summaries"])])}

Rate each document as RELEVANT or NOT_RELEVANT. Consider if the document contains information that helps answer the question.
"""

    grade_response = llm.generate_response(grade_prompt)
    logger.debug(f"Grading response: {grade_response}")

    graded = [
        doc
        for doc, summary in zip(state["documents"], state["summaries"])
        if "RELEVANT" in grade_response.upper()
        or summary[:100] in grade_response.upper()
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
    workflow.add_node("summarization", summarization_agent)
    workflow.add_node("grading", grading_agent)
    workflow.add_node("response", response_agent)

    workflow.set_entry_point("manager")
    workflow.add_edge("manager", "retrieval")
    workflow.add_edge("retrieval", "summarization")
    workflow.add_edge("summarization", "grading")
    workflow.add_edge("grading", "response")
    workflow.add_edge("response", END)

    return workflow.compile()


def run_chroma_rag(prompt: str, llm_type: str = "ollama") -> str:
    graph = build_chroma_rag_graph()
    initial_state = ChromaRAGState(
        prompt=prompt,
        documents=[],
        summaries=[],
        graded_documents=[],
        response="",
        llm_type=llm_type,
    )
    result = graph.invoke(initial_state)
    return result["response"]
