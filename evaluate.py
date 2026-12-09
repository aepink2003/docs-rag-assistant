"""Retrieval evaluation.

For each question in eval/questions.json we know which document holds the answer.
We measure:
  * hit@k   - is the correct document among the top-k retrieved chunks?
  * MRR     - mean reciprocal rank of the first chunk from the correct document
  * abstain - for questions the documents cannot answer, does the pipeline say so?
"""

import json
from pathlib import Path

QUESTIONS_FILE = Path("eval/questions.json")


def load_questions(path: Path = QUESTIONS_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def score_retrieval(index, questions: list[dict], k: int = 3, min_score: float = 0.30) -> dict:
    """Pure retrieval metrics. Needs only an index, not a generator."""
    answerable = [q for q in questions if q.get("doc")]
    unanswerable = [q for q in questions if not q.get("doc")]

    hits = 0
    reciprocal_ranks = []
    misses = []
    for q in answerable:
        results = index.search(q["question"], k=k)
        docs = [chunk.doc for chunk, _ in results]
        if q["doc"] in docs:
            hits += 1
            reciprocal_ranks.append(1 / (docs.index(q["doc"]) + 1))
        else:
            reciprocal_ranks.append(0.0)
            misses.append((q["question"], q["doc"], docs))

    abstained = 0
    for q in unanswerable:
        results = index.search(q["question"], k=1)
        if not results or results[0][1] < min_score:
            abstained += 1

    return {
        "answerable": len(answerable),
        f"hit@{k}": hits / len(answerable) if answerable else 0.0,
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0,
        "unanswerable": len(unanswerable),
        "abstain_rate": abstained / len(unanswerable) if unanswerable else 0.0,
        "misses": misses,
    }


def run_eval(index, k: int = 3, min_score: float = 0.30, with_answers: bool = False) -> dict:
    questions = load_questions()
    metrics = score_retrieval(index, questions, k=k, min_score=min_score)

    print(f"Answerable questions : {metrics['answerable']}")
    print(f"hit@{k}               : {metrics[f'hit@{k}']:.2f}")
    print(f"MRR                  : {metrics['mrr']:.2f}")
    print(f"Unanswerable questions: {metrics['unanswerable']}")
    print(f"Abstain rate         : {metrics['abstain_rate']:.2f} (min score {min_score})")
    for question, expected, got in metrics["misses"]:
        print(f"  MISS: {question!r} expected {expected}, got {got}")

    if with_answers:
        from rag.generator import HFGenerator
        from rag.pipeline import RagPipeline

        pipeline = RagPipeline(index, HFGenerator(), k=k, min_score=min_score)
        print("\nGenerated answers:")
        for q in questions:
            answer = pipeline.ask(q["question"])
            print(f"- Q: {q['question']}\n  A: {answer.text}")
    return metrics
