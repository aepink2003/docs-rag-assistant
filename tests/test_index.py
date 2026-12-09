import pytest

from fakes import HashingEmbedder
from rag.chunking import Chunk
from rag.index import VectorIndex

CHUNKS = [
    Chunk("cooking.md", 0, "simmer the tomato sauce with garlic and basil"),
    Chunk("cars.md", 0, "the engine needs oil and a new brake pad"),
    Chunk("music.md", 0, "the singer practised scales and rhythm every morning"),
]


def make_index():
    index = VectorIndex(HashingEmbedder())
    index.build(CHUNKS)
    return index


def test_search_returns_most_similar_chunk_first():
    results = make_index().search("brake pad and engine oil", k=3)
    assert results[0][0].doc == "cars.md"


def test_scores_are_sorted_best_first():
    scores = [s for _, s in make_index().search("garlic sauce", k=3)]
    assert scores == sorted(scores, reverse=True)


def test_k_larger_than_index_is_capped():
    assert len(make_index().search("anything", k=50)) == len(CHUNKS)


def test_search_before_build_raises():
    with pytest.raises(RuntimeError):
        VectorIndex(HashingEmbedder()).search("hello")


def test_build_with_no_chunks_raises():
    with pytest.raises(ValueError):
        VectorIndex(HashingEmbedder()).build([])


def test_save_and_load_round_trip(tmp_path):
    original = make_index()
    original.save(tmp_path)

    restored = VectorIndex(HashingEmbedder())
    restored.load(tmp_path)

    assert restored.chunks == original.chunks
    assert restored.search("rhythm and scales", k=1)[0][0].doc == "music.md"
