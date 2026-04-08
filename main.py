from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma

# Configuration
DB_DIR = "chroma_db"
MODEL_NAME = "gemma4:31b"

# Define the state of our graph
class State(TypedDict):
    query: str
    context: List[str]
    response: str

# Node 1: Retrieve relevant documents from ChromaDB
def retrieve(state: State):
    print("Retrieving documents...")
    # Initialize embeddings and Chroma
    embeddings = OllamaEmbeddings(model="embeddinggemma:300m")
    vectorstore = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings
    )

    # Perform similarity search
    docs = vectorstore.similarity_search(query=state["query"])

    # Extract content from documents
    context = [doc.page_content for doc in docs]
    return {"context": context}

# Node 2: Generate answer based on the retrieved context
def generate(state: State):
    print("Generating response...")
    llm = ChatOllama(
        model=MODEL_NAME,
        temperature=0,
    )

    # Create the RAG prompt
    context_text = "\n\n".join(state["context"])
    prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, just say that you don't know. "
        "Use three sentences maximum and keep the answer concise.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {state['query']}\n\n"
        "Answer:"
    )

    print(prompt)
    # exit()

    response = llm.invoke(prompt)
    return {"response": response.content}

# Build the graph
workflow = StateGraph(State)

# Add the nodes
workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)

# Define the edges
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

# Compile the graph
app = workflow.compile()

if __name__ == "__main__":
    # Example query
    user_query = "What is the main topic of the provided documents?"

    print(f"Sending query: {user_query}")
    # Note: Ensure ingest.py has been run first to populate ChromaDB
    result = app.invoke({"query": user_query})
    print(f"\nFinal Response:\n{result['response']}")
