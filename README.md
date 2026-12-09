# docs-rag-assistant

A small retrieval-augmented generation (RAG) pipeline that answers questions from a folder of text documents, with a retrieval evaluation, unit tests, and CI.

It is a learning project built to understand the moving parts of RAG, not a production system.

## How it works

```
documents --> chunk --> embed --> FAISS index
                                      |
question --> embed --> top-k chunks --+--> relevance filter --> prompt --> Hugging Face LLM --> answer + sources
```

1. **Chunking** (`src/rag/chunking.py`): documents are split into ~120-word chunks with a 30-word overlap.
2. **Embeddings** (`src/rag/embedder.py`): each chunk is turned into a vector with the Hugging Face model `sentence-transformers/all-MiniLM-L6-v2`. Vectors are normalised, so inner product equals cosine similarity.
3. **Vector search** (`src/rag/index.py`): chunk vectors live in a FAISS `IndexFlatIP`. The index can be saved to and loaded from disk.
4. **Relevance filter + abstain** (`src/rag/pipeline.py`): chunks scoring below a threshold (0.30) are dropped from the prompt. If even the best chunk is below it, the pipeline answers "I don't know" instead of guessing.
5. **Generation** (`src/rag/generator.py`): the remaining chunks and the question go into a prompt for `google/flan-t5-base`, which runs locally. The answer is printed with its source chunks and similarity scores.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python cli.py ingest                              # embed data/docs and build the index
python cli.py ask "What is an incremental load?"  # ask a question
python cli.py eval                                # retrieval metrics
python cli.py eval --answers                      # also print generated answers
```

The first run downloads the two Hugging Face models (about 1.1 GB in total). To use your own documents, put `.md` or `.txt` files in `data/docs/` (or pass `--docs`) and run `ingest` again.

## Results

The sample corpus is 6 short documents (12 chunks) that I wrote for this project, and `eval/questions.json` holds 15 questions with a known source document plus 3 questions the documents cannot answer.

| Metric | Result |
| --- | --- |
| Retrieval hit@3 (correct document in the top 3) | 15 / 15 |
| MRR | 1.00 |
| Abstained on unanswerable questions | 3 / 3 |
| Generated answers judged correct (read by hand) | 14 / 15, 1 weak |

Top-1 similarity scores were 0.48 to 0.66 for answerable questions and below 0.05 for unanswerable ones, so the 0.30 threshold sits in a wide gap.

**Caveats.** The corpus is tiny, the questions were written by me from the documents, and the answers were graded by me, so these numbers are optimistic. They show the pipeline works, not that it would hold up on a large or messy corpus.

### One bug found with the eval

My first run answered 12 of 15 questions correctly even though retrieval was perfect. In the failures the right chunk was ranked first, but the top 3 chunks all went into the prompt and `flan-t5-base` sometimes answered from a low-scoring, irrelevant one (for example, it answered "What does ETL stand for?" with text about bills of materials). Dropping chunks below the relevance threshold from the prompt fixed two of the three failures. The remaining weak answer (for "What is a where-used lookup?") describes why the lookup is useful instead of what it is.

## Tests and CI

```bash
pip install -r requirements-dev.txt
pytest
```

22 tests cover chunking, the FAISS index (including save and load), the prompt, the relevance filter, abstention, and the eval scoring. They use a small hashing embedder and a stub generator, so they run offline in about a second and need no model downloads. The core logic is 100% covered; the two thin wrappers that load Hugging Face models are exercised only by the end-to-end run above. GitHub Actions runs the suite on every push (`.github/workflows/tests.yml`).

## Limitations and next steps

- `flan-t5-base` is small. It follows the context well for short factual questions but is weak at longer or multi-step answers. A larger model would do better.
- Chunks are cut by word count, not by headings or sentences.
- Retrieval uses only embeddings. Adding keyword search (BM25) and a re-ranker would help on exact terms such as part numbers.
- The eval is small and measures retrieval and abstention only. Next: a larger, messier corpus and an automatic check that answers are supported by the retrieved text.
- There is no monitoring, caching, or API. It is a command line tool.

## Project layout

```
cli.py              command line: ingest / ask / eval
evaluate.py         hit@k, MRR, and abstain rate
src/rag/            chunking, embedder, index, generator, pipeline
data/docs/          sample documents (written for this project)
eval/questions.json evaluation questions
tests/              pytest suite
```
