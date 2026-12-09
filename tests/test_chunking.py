import pytest

from rag.chunking import build_chunks, chunk_text, load_documents


def test_short_text_is_one_chunk():
    assert chunk_text("one two three", size=10, overlap=2) == ["one two three"]


def test_empty_text_gives_no_chunks():
    assert chunk_text("   ", size=10, overlap=2) == []


def test_chunks_overlap_by_requested_words():
    text = " ".join(str(i) for i in range(20))
    chunks = chunk_text(text, size=10, overlap=3)
    first, second = chunks[0].split(), chunks[1].split()
    assert first[-3:] == second[:3]


def test_every_word_appears_in_some_chunk():
    words = [str(i) for i in range(57)]
    chunks = chunk_text(" ".join(words), size=10, overlap=2)
    covered = {w for c in chunks for w in c.split()}
    assert covered == set(words)


def test_no_chunk_is_longer_than_size():
    chunks = chunk_text(" ".join(["w"] * 95), size=20, overlap=5)
    assert all(len(c.split()) <= 20 for c in chunks)


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_bad_settings_raise(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("a b c", size=size, overlap=overlap)


def test_build_chunks_keeps_source_and_position():
    chunks = build_chunks({"a.md": " ".join(["x"] * 30)}, size=10, overlap=0)
    assert [c.doc for c in chunks] == ["a.md"] * 3
    assert [c.chunk_id for c in chunks] == [0, 1, 2]


def test_load_documents_reads_md_and_txt(tmp_path):
    (tmp_path / "a.md").write_text("alpha")
    (tmp_path / "b.txt").write_text("beta")
    (tmp_path / "c.pdf").write_text("ignored")
    assert load_documents(tmp_path) == {"a.md": "alpha", "b.txt": "beta"}


def test_load_documents_raises_when_folder_has_no_documents(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path)
