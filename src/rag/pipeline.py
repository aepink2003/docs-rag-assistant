"""Glue: retrieve chunks for a question, then generate a grounded answer."""

from dataclasses import dataclass

from .chunking import Chunk
from .generator import build_prompt
from .index import VectorIndex

# If even the best chunk is less similar than this, the question is treated as
# outside the documents and the pipeline abstains instead of guessing.
DEFAULT_MIN_SCORE = 0.30
NO_ANSWER = "I don't know based on the provided documents."


@dataclass
class Answer:
    question: str
    text: str
    sources: list[tuple[Chunk, float]]
    abstained: bool


class RagPipeline:
    def __init__(self, index: VectorIndex, generator, k: int = 3, min_score: float = DEFAULT_MIN_SCORE):
        self.index = index
        self.generator = generator
        self.k = k
        self.min_score = min_score

    def ask(self, question: str) -> Answer:
        hits = self.index.search(question, k=self.k)
        if not hits or hits[0][1] < self.min_score:
            return Answer(question, NO_ANSWER, hits, abstained=True)

        # Only pass chunks that are actually relevant. Weak chunks add noise and
        # a small generator can pick its answer from the wrong one.
        context = [chunk for chunk, score in hits if score >= self.min_score]
        prompt = build_prompt(question, context)
        text = self.generator.generate(prompt)
        return Answer(question, text, hits, abstained=False)
