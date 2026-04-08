import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# Configuration
INPUT_DIR = "inputs"
DB_DIR = "chroma_db"
MODEL_NAME = "embeddinggemma:300m"

def ingest_pdfs():
    # 1. Load PDFs from the inputs directory
    print(f"Loading PDFs from {INPUT_DIR}...")
    loader = DirectoryLoader(
        INPUT_DIR,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )
    docs = loader.load()

    if not docs:
        print("No PDF files found in the inputs directory.")
        return

    print(f"Loaded {len(docs)} pages.")

    # 2. Split documents into chunks
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")

    # 3. Initialize Ollama Embeddings
    embeddings = OllamaEmbeddings(model=MODEL_NAME)

    # 4. Store in ChromaDB
    print(f"Storing chunks in ChromaDB at {DB_DIR}...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )

    print("Ingestion complete!")

if __name__ == "__main__":
    # Ensure inputs directory exists
    if not os.path.exists(INPUT_DIR):
        os.makedirs(INPUT_DIR)
        print(f"Created {INPUT_DIR} directory. Please add PDFs and run again.")
    else:
        ingest_pdfs()
