from typing import TypedDict

from langgraph.graph import StateGraph, START, END


class GeneralState(TypedDict):
    prompt: str
    response: str


def build_general_graph(llm):
    """Build a simple graph that passes the prompt directly to the LLM."""

    def llm_node(state: GeneralState) -> GeneralState:
        response = llm.generate_response(state["prompt"])
        return {"response": response}

    graph = StateGraph(GeneralState)
    graph.add_node("llm", llm_node)
    graph.add_edge(START, "llm")
    graph.add_edge("llm", END)

    return graph.compile()


def run_general(llm, prompt: str) -> str:
    app = build_general_graph(llm)
    result = app.invoke({"prompt": prompt, "response": ""})
    return result["response"]
