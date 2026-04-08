# Simple RAG with swappable LLM

The main concept that I want to explore with this rpoject is building a simple RAG system that can utilize different
retrieval systems. Swap between LLMs.

# Main Components

## Swappable LLM
This allows for an LLM to be local or remote. When it is remote, it can be swapped to any LLM.
- Local LLM: Ollama
- Remote LLM: And this for right now can be swappable to Gemini or OpenAI

## Vector DB
For now we will use ChromaDB to store documents so they can be retrieved later.

### Inputs
An ingestion script will be used to ingest PDFs, text documents and web pages.
It will do this by taking an argument and determining what type of document it is.
- PDF will have a .pdf extension and will be ingested using PyPDF
- Text will have a .txt extension and will be ingested using the default Python tokenizer
- Web Page this will have a http:// or https:// prefix and will be ingested using the default langchain web scraper

# Project Structure
```
--> src
    --> ingestion
        --> web_ingestion.py
        --> pdf_ingestion.py
        --> text_ingestion.py
    --> storage
        --> chroma_retrieval.py
        --> chroma_insertion.py
    --> graphs
        --> chroma_rag.py
        --> general.py
    --> llms
        --> ollama_llm.py
        --> openai_llm.py
        --> gemini_llm .py
    --> utils
        --> config.py
        --> logger.py
--> scripts
    --> parse.py
    --> prompt.py
--> .env
```

## Scripts
- **parse.py** will take an argument, determine what type of document it is, and then utilize the appropriate ingestion script.
- **prompt.py** will take a prompt, retrieve the relevant documents, and then return the response.

## Graphs
This refers to the LangGraph orchestration that needs to be built.

1. **Chroma RAG**: 
   Manager Agent --> Vector Database retrieval agent & grader agent --> Response Agent

    - The manager agent: Coordinates the retrieval and grading of the documents.
    - The retrieval agent: Retrieves the relevant documents from the vector database.
    - The grading agent: Grades the retrieved documents for their relevance to the prompt.
    - The response agent: Receives the retrieved documents and generates the final response based on those documents and the prompt.
   
2. **General**: This is very simple. It takes the prompt and asks the LLM to generate a response.


### Ingestion Classes
To simplify the code and make everything swappable, there will be three ingestion classes with the same interface.
- **PDFIngestion**
- **TextIngestion**
- **WebIngestion**
- 
#### Interface Definition
- **chunks_from_resource(resource_path: str) -> List[Chunks]**: This will take a file path and return the chunks needed to be stored in the vector database.

### Storage Classes
We'll store the ChromaDB in the `chroma_db` directory.
- **ChromaInsertion**: This will take the chunks from the ingestion classes and store them in the vector database.
- **ChromaRetrieval**: This will retrieve the relevant documents from the vector database.

#### General Info
- Utilize langchain's RecursiveCharacterTextSplitter to split the text into chunks.
- The chunk size will be 10,000 characters with a standard chunk overlap of 5%

### LLM Classes
The LLM classes will have a shared interface so they can be swapped out easily.
- **OllamaLLM**: This will be the local LLM.
- **OpenAILLM**: This will be the remote LLM.
- **GeminiLLM**: This will be the remote LLM.

#### Interface Definition
- **generate_response(prompt: str) -> str**: This will take a prompt and return a response.
- **__init__(config: Config)**: This will take a config object and use it to initialize the LLM.
- **sources(documents: List[Document])**: This sets a list of ducuments on the class and if they are present during the response generation process they will be used.

### Utils
- **Config**: This will be used to store to determine the LLM configuration. For now, we'll always use ChromaDB and the same embedding model for the vector database. The config will look in the .env files and pull out required API keys and such so they can be passed into whichever LLM class to be used properly
- **Logger**: This will be used to log messages to a file at `logs/{env}.log` and also to print them out if they're in debug mode.

### .env
This will contain the following be stored here with development values:
- **ENV**: This will be development or production, set to development for now.
- **API_KEY**: This will be the API key for the LLM.
- **EMBEDDING_MODEL**: This will be the embedding model to be used. This will be `mxbai-embed-large` in development.
- **DEBUG**: This will be used to determine whether or not to print out messages to the console.
- **LOG_FILE**: This will be the name of the log file.
- **LLM_MODEL**: This will be the LLM model to be used.
- **LLM_IMAGE_MODEL**: This will be the LLM image model to be used.
- **OLLAMA_BASE_URL**: This will be set to `http://localhost:11434`  in development.