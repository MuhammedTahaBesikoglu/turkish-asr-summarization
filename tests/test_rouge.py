"""Tests for Turkish-aware ROUGE."""

import pytest

from src.evaluation.rouge import TurkishTokenizer, rouge_scores

rouge_scorer = pytest.importorskip("rouge_score.rouge_scorer")


def test_tokenizer_keeps_turkish_letters() -> None:
    assert TurkishTokenizer().tokenize("Işık şık değil, İstanbul'a 2024'te gitti.") == [
        "ışık",
        "şık",
        "değil",
        "istanbula",
        "2024te",
        "gitti",
    ]


def test_default_rouge_score_tokenizer_breaks_turkish() -> None:
    # Documents why the custom tokenizer exists: different words collide by default.
    default = rouge_scorer.RougeScorer(["rouge1"])
    assert default.score("ışık", "şık")["rouge1"].fmeasure == 1.0
    assert rouge_scores(["ışık"], ["şık"])["rouge1"]["f1"] == 0.0


def test_rouge_scores_identical_and_disjoint() -> None:
    result = rouge_scores(["Toplantıda bütçe onaylandı."], ["toplantıda bütçe onaylandı"])
    for name in ("rouge1", "rouge2", "rougeL"):
        assert result[name]["f1"] == 100.0
    assert rouge_scores(["bir iki"], ["üç dört"])["rouge1"]["f1"] == 0.0


def test_rouge_scores_partial_overlap_and_mean() -> None:
    # Pair 1: 2 of 4 unigrams shared -> P = R = F1 = 50; pair 2: identical -> 100.
    result = rouge_scores(["a b c d", "x y"], ["a b e f", "x y"])
    assert result["rouge1"]["f1"] == pytest.approx(75.0)
    assert result["rouge2"]["f1"] == pytest.approx((100 / 3 + 100) / 2, abs=0.01)
    assert [round(e["rouge1"]) for e in result["per_example"]] == [50, 100]


def test_rouge_scores_validates_input() -> None:
    with pytest.raises(ValueError, match="references vs"):
        rouge_scores(["a"], [])
    with pytest.raises(ValueError, match="No references"):
        rouge_scores([], [])
