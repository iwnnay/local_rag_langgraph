from typing import TypedDict

from src.llms import get_llm
from src.utils.config import config
from src.utils.logger import logger


class GeneralState(TypedDict):
    prompt: str
    response: str
    llm_type: str


def general_agent(state: GeneralState) -> dict:
    logger.info(
        f"General agent: Generating response using {state.get('llm_type', 'ollama')}"
    )
    llm = get_llm(state.get("llm_type", "ollama"), config)
    response = llm.generate_response(state["prompt"])
    return {"response": response}


def build_general_graph():
    from langgraph.graph import StateGraph, END

    workflow = StateGraph(GeneralState)

    workflow.add_node("general", general_agent)

    workflow.set_entry_point("general")
    workflow.add_edge("general", END)

    return workflow.compile()


def run_general(prompt: str, llm_type: str = "ollama") -> str:
    graph = build_general_graph()
    initial_state = GeneralState(
        prompt=prompt,
        response="",
        llm_type=llm_type,
    )
    result = graph.invoke(initial_state)
    return result["response"]
