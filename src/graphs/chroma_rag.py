from typing import TypedDict, List

from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END


class ChromaRAGState(TypedDict):
    prompt: str
    documents: List[Document]
    response: str


def build_chroma_rag_graph(llm, retriever):
    """
    Build a RAG graph:
      START -> retrieve -> grade -> respond -> END
    """

    def retrieve_node(state: ChromaRAGState) -> ChromaRAGState:
        docs = retriever.retrieve(state["prompt"])
        return {"documents": docs}

    def grade_node(state: ChromaRAGState) -> ChromaRAGState:
        relevant = []
        for doc in state["documents"]:
            grade_prompt = (
                f'Is the following document relevant to the question "{state["prompt"]}"? '
                f"Answer only yes or no.\n\nDocument:\n{doc.page_content}"
            )
            answer = llm.generate_response(grade_prompt).strip().lower()
            if answer.startswith("yes"):
                relevant.append(doc)
        return {"documents": relevant}

    def respond_node(state: ChromaRAGState) -> ChromaRAGState:
        llm.sources(state["documents"])
        response = llm.generate_response(state["prompt"])
        llm.sources([])  # clear after use
        return {"response": response}

    graph = StateGraph(ChromaRAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("respond", respond_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_edge("grade", "respond")
    graph.add_edge("respond", END)

    return graph.compile()


def run_chroma_rag(llm, retriever, prompt: str) -> str:
    app = build_chroma_rag_graph(llm, retriever)
    result = app.invoke({"prompt": prompt, "documents": [], "response": ""})
    return result["response"]
