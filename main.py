import argparse

from src.graphs import run_chroma_rag, run_general
from src.utils.logger import logger


def main():
    parser = argparse.ArgumentParser(description="LangGraph RAG System")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    rag_parser = subparsers.add_parser("rag", help="Run RAG query")
    rag_parser.add_argument("prompt", help="The prompt/question to answer")
    rag_parser.add_argument(
        "--llm",
        default="ollama",
        choices=["ollama", "openai", "gemini"],
        help="LLM type to use",
    )

    general_parser = subparsers.add_parser("general", help="Run general LLM query")
    general_parser.add_argument("prompt", help="The prompt to answer")
    general_parser.add_argument(
        "--llm",
        default="ollama",
        choices=["ollama", "openai", "gemini"],
        help="LLM type to use",
    )

    args = parser.parse_args()

    if args.command == "rag":
        logger.info(f"Running RAG query: {args.prompt}")
        response = run_chroma_rag(args.prompt, args.llm)
        print(f"\nResponse:\n{response}")

    elif args.command == "general":
        logger.info(f"Running general query: {args.prompt}")
        response = run_general(args.prompt, args.llm)
        print(f"\nResponse:\n{response}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
