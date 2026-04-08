"""
LangGraph RAG — entry point.

Usage:
    uv run main.py

For ingesting documents:
    uv run scripts/parse.py <file.pdf|file.txt|https://...>

For querying:
    uv run scripts/prompt.py "<question>"            # RAG mode
    uv run scripts/prompt.py "<question>" --general  # direct LLM
"""


def main():
    print(__doc__)


if __name__ == "__main__":
    main()
