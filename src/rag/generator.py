"""Generate an answer from retrieved context with a Hugging Face seq2seq model."""

from .chunking import Chunk

DEFAULT_MODEL = "google/flan-t5-base"

PROMPT_TEMPLATE = (
    "Answer the question using only the context below. "
    "If the context does not contain the answer, reply exactly: I don't know.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    """Put the retrieved chunks and the question into one prompt."""
    context = "\n\n".join(f"[{c.doc}] {c.text}" for c in chunks)
    return PROMPT_TEMPLATE.format(context=context, question=question)


class HFGenerator:
    """Loads a Hugging Face text-to-text model lazily and answers prompts."""

    def __init__(self, model_name: str = DEFAULT_MODEL, max_new_tokens: int = 96):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self._tokenizer = None
        self._model = None

    def _load(self):
        if self._model is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        return self._tokenizer, self._model

    def generate(self, prompt: str) -> str:
        tokenizer, model = self._load()
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        output = model.generate(**inputs, max_new_tokens=self.max_new_tokens, num_beams=2)
        return tokenizer.decode(output[0], skip_special_tokens=True).strip()
