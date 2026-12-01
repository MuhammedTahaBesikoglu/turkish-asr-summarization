"""Tests for the XL-Sum helpers that need no download."""

import pytest

from src.data.xlsum import load_xlsum, sample_examples


def test_sample_examples_is_fixed_and_keeps_order() -> None:
    examples = [{"id": str(i)} for i in range(100)]
    first = sample_examples(examples, 10, seed=42)
    assert first == sample_examples(examples, 10, seed=42)
    assert len(first) == 10
    ids = [int(e["id"]) for e in first]
    assert ids == sorted(ids)
    assert sample_examples(examples, 10, seed=1) != first


def test_sample_examples_returns_all_when_not_limited() -> None:
    examples = [{"id": "a"}, {"id": "b"}]
    assert sample_examples(examples, None, seed=0) == examples
    assert sample_examples(examples, 5, seed=0) == examples


def test_load_xlsum_rejects_unknown_split_before_downloading() -> None:
    with pytest.raises(ValueError, match="split must be one of"):
        load_xlsum("repo", "rev", "archive", "dev")
