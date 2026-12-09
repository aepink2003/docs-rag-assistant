"""Command line interface: build the index, ask questions, run the eval.

    python cli.py ingest              # embed data/docs and save the index
    python cli.py ask "What is a where-used lookup?"
    python cli.py eval                # retrieval metrics (no generation needed)
    python cli.py eval --answers      # also print generated answers
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from rag.chunking import build_chunks, load_documents  # noqa: E402
from rag.embedder import SentenceTransformerEmbedder  # noqa: E402
from rag.generator import HFGenerator  # noqa: E402
from rag.index import VectorIndex  # noqa: E402
from rag.pipeline import DEFAULT_MIN_SCORE, RagPipeline  # noqa: E402

DOCS_DIR = Path("data/docs")
INDEX_DIR = Path("index")


def cmd_ingest(args):
    docs = load_documents(args.docs)
    chunks = build_chunks(docs, size=args.size, overlap=args.overlap)
    index = VectorIndex(SentenceTransformerEmbedder())
    index.build(chunks)
    index.save(INDEX_DIR)
    print(f"Indexed {len(chunks)} chunks from {len(docs)} documents into {INDEX_DIR}/")


def load_index() -> VectorIndex:
    index = VectorIndex(SentenceTransformerEmbedder())
    index.load(INDEX_DIR)
    return index


def cmd_ask(args):
    pipeline = RagPipeline(load_index(), HFGenerator(), k=args.k, min_score=args.min_score)
    answer = pipeline.ask(args.question)
    print(f"\nAnswer: {answer.text}\n")
    print("Sources:")
    for chunk, score in answer.sources:
        print(f"  {score:.3f}  {chunk.doc} (chunk {chunk.chunk_id})")


def cmd_eval(args):
    from evaluate import run_eval

    run_eval(load_index(), k=args.k, min_score=args.min_score, with_answers=args.answers)


def main():
    parser = argparse.ArgumentParser(description="Small RAG pipeline over local documents.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="chunk, embed, and index the documents")
    p.add_argument("--docs", default=str(DOCS_DIR))
    p.add_argument("--size", type=int, default=120, help="words per chunk")
    p.add_argument("--overlap", type=int, default=30, help="words shared between chunks")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="ask a question")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=3, help="chunks to retrieve")
    p.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval", help="measure retrieval quality on eval/questions.json")
    p.add_argument("-k", type=int, default=3)
    p.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    p.add_argument("--answers", action="store_true", help="also generate answers")
    p.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
