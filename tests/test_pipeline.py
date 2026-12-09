from fakes import EchoGenerator, HashingEmbedder
from evaluate import score_retrieval
from rag.chunking import Chunk
from rag.generator import build_prompt
from rag.index import VectorIndex
from rag.pipeline import NO_ANSWER, RagPipeline

CHUNKS = [
    Chunk("cooking.md", 0, "simmer the tomato sauce with garlic and basil"),
    Chunk("cars.md", 0, "the engine needs oil and a new brake pad"),
]


def make_pipeline(min_score=0.3):
    index = VectorIndex(HashingEmbedder())
    index.build(CHUNKS)
    generator = EchoGenerator()
    return RagPipeline(index, generator, k=2, min_score=min_score), generator


def test_prompt_contains_question_and_source_labelled_context():
    prompt = build_prompt("How do I cook sauce?", CHUNKS)
    assert "How do I cook sauce?" in prompt
    assert "[cooking.md] simmer the tomato sauce" in prompt
    assert "only the context" in prompt


def test_answerable_question_calls_generator_with_retrieved_context():
    pipeline, generator = make_pipeline()
    answer = pipeline.ask("what does the engine need, oil and brake pad?")
    assert not answer.abstained
    assert answer.text == "stub answer"
    assert "[cars.md]" in generator.prompts[0]


def test_weak_chunks_are_left_out_of_the_prompt():
    pipeline, generator = make_pipeline()
    pipeline.ask("what does the engine need, oil and brake pad?")
    prompt = generator.prompts[0]
    assert "[cars.md]" in prompt
    assert "[cooking.md]" not in prompt


def test_off_topic_question_abstains_without_calling_generator():
    pipeline, generator = make_pipeline()
    answer = pipeline.ask("zebra quantum telescope")
    assert answer.abstained
    assert answer.text == NO_ANSWER
    assert generator.prompts == []


def test_retrieval_scoring_counts_hits_and_abstentions():
    index = VectorIndex(HashingEmbedder())
    index.build(CHUNKS)
    questions = [
        {"question": "engine oil and brake pad", "doc": "cars.md"},
        {"question": "tomato sauce garlic basil", "doc": "cooking.md"},
        {"question": "zebra quantum telescope", "doc": None},
    ]
    metrics = score_retrieval(index, questions, k=1, min_score=0.3)
    assert metrics["hit@1"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["abstain_rate"] == 1.0
