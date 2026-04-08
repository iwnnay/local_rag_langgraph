from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama

# Define the state of our graph
class State(TypedDict):
    prompt: str
    response: str

# Define the node that calls Ollama
def call_ollama(state: State):
    # Initialize the Ollama model
    # Assumes Ollama server is running locally on default port 11434
    llm = ChatOllama(
        model="gemma4:31b",
        temperature=0,
    )

    response = llm.invoke(state["prompt"])
    return {"response": response.content}

# Build the graph
workflow = StateGraph(State)

# Add the node
workflow.add_node("agent", call_ollama)

# Define the edges
workflow.add_edge(START, "agent")
workflow.add_edge("agent", END)

# Compile the graph
app = workflow.compile()

if __name__ == "__main__":
    # Example prompt
    user_prompt = "What is the status of the Iran War?"

    print(f"Sending prompt: {user_prompt}")
    result = app.invoke({"prompt": user_prompt})
    print(f"Response: {result['response']}")
