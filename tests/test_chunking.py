"""Tests for transcript chunking (word count stands in for the model tokenizer)."""

import pytest

from src.summarization.chunking import chunk_text, pack, split_long_sentence, split_sentences


def words(text: str) -> int:
    return len(text.split())


def test_split_sentences_on_terminal_punctuation() -> None:
    text = "Toplantı başladı. Bütçe konuşuldu mu? Evet! Sonra ara verildi…  Kapanış yapıldı"
    assert split_sentences(text) == [
        "Toplantı başladı.",
        "Bütçe konuşuldu mu?",
        "Evet!",
        "Sonra ara verildi…",
        "Kapanış yapıldı",
    ]


def test_split_sentences_handles_turkish_capitals_and_quotes() -> None:
    text = 'Dedi ki: "Yarın geliyorum." İzmir\'e gitti. Şimdi (yeni) dönem. Çok iyi.'
    assert split_sentences(text) == [
        'Dedi ki: "Yarın geliyorum."',
        "İzmir'e gitti.",
        "Şimdi (yeni) dönem.",
        "Çok iyi.",
    ]


def test_split_sentences_keeps_ordinals_and_lowercase_continuations() -> None:
    text = "Bu yapı 15. yüzyıla ait. Dr. bey ise gelmedi."
    assert split_sentences(text) == ["Bu yapı 15. yüzyıla ait.", "Dr. bey ise gelmedi."]
    # Trade-off: a sentence starting with a digit is not split off, because "3." could be
    # an ordinal. Chunks stay correct, only slightly less even.
    assert split_sentences("Gitti. 3. madde ertelendi.") == ["Gitti. 3. madde ertelendi."]


def test_split_sentences_empty_and_whitespace() -> None:
    assert split_sentences("") == []
    assert split_sentences("  \n ") == []
    assert split_sentences("noktalama yok\n  hiç") == ["noktalama yok hiç"]


def test_split_long_sentence_windows_fit_budget() -> None:
    sentence = " ".join(f"k{i}" for i in range(10))
    pieces = split_long_sentence(sentence, 4, words)
    assert pieces == ["k0 k1 k2 k3", "k4 k5 k6 k7", "k8 k9"]
    assert split_long_sentence("kısa cümle", 4, words) == ["kısa cümle"]


def test_split_long_sentence_rechecks_real_count() -> None:
    # A counter where joining costs extra tokens: the per-word estimate (1 each) is too
    # low, so windows must be shrunk until the real count fits.
    def costly(text: str) -> int:
        n = len(text.split())
        return n if n == 1 else 2 * n

    pieces = split_long_sentence("a b c d e f", 4, costly)
    assert all(costly(p) <= 4 for p in pieces)
    assert " ".join(pieces) == "a b c d e f"


def test_pack_respects_budget_and_order() -> None:
    units = ["a b", "c d", "e", "f g h", "i"]
    pieces = pack(units, 4, words)
    assert pieces == ["a b c d", "e f g h", "i"]


def test_pack_overlap_repeats_previous_unit_when_it_fits() -> None:
    units = ["a b", "c d", "e f"]
    assert pack(units, 4, words, overlap=1) == ["a b c d", "c d e f"]
    # The overlap is dropped when it does not fit with the next unit.
    assert pack(["a b", "c d", "e f g"], 4, words, overlap=1) == ["a b c d", "e f g"]


def test_pack_oversized_unit_is_its_own_piece() -> None:
    assert pack(["a", "b c d e f", "g"], 3, words) == ["a", "b c d e f", "g"]


def test_pack_separator_is_counted() -> None:
    def chars(text: str) -> int:
        return len(text)

    assert pack(["ab", "cd"], 4, chars, separator="\n") == ["ab", "cd"]
    assert pack(["ab", "cd"], 5, chars, separator="\n") == ["ab\ncd"]


def test_pack_validates_arguments() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        pack(["a"], 0, words)
    with pytest.raises(ValueError, match="overlap"):
        pack(["a"], 2, words, overlap=-1)


def test_chunk_text_covers_all_text_within_budget() -> None:
    sentences = [f"Cümle {i} burada bitiyor." for i in range(20)]  # 4 words each
    text = " ".join(sentences)
    chunks = chunk_text(text, 10, words, overlap_sentences=1)
    assert all(words(c) <= 10 for c in chunks)
    for sentence in sentences:
        assert any(sentence in c for c in chunks)
    # Each chunk after the first starts with the last sentence of the previous chunk.
    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert current.startswith(split_sentences(previous)[-1])


def test_chunk_text_without_punctuation_falls_back_to_word_windows() -> None:
    text = " ".join(["kelime"] * 25)
    chunks = chunk_text(text, 10, words, overlap_sentences=1)
    assert [words(c) for c in chunks] == [10, 10, 5]


def test_chunk_text_short_and_empty() -> None:
    assert chunk_text("Kısa bir metin.", 100, words) == ["Kısa bir metin."]
    assert chunk_text("", 100, words) == []
