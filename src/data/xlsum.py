"""Load the Turkish part of XL-Sum (BBC Türkçe article/summary pairs).

The Hub repository ``csebuetnlp/xlsum`` only offers a loading script, which ``datasets``
5.x no longer runs, so the per-language archive is downloaded at a pinned revision and the
JSON-lines file of the split is read from it. License: CC-BY-NC-SA 4.0 (evaluation only;
the texts are not committed to this repository).
"""

from __future__ import annotations

import json
import random
import tarfile
from typing import Any

SPLITS = ("train", "val", "test")


def load_xlsum(
    repo: str, revision: str, archive: str, split: str, language: str = "turkish"
) -> list[dict[str, str]]:
    """Return the examples of ``split`` as dicts with ``id, url, title, summary, text``.

    Args:
        repo: Hub dataset id, e.g. ``csebuetnlp/xlsum``.
        revision: Commit hash of the dataset repository (pinned for reproducibility).
        archive: Path of the language archive inside the repository.
        split: ``train``, ``val`` or ``test``.
        language: Language prefix of the JSON-lines files in the archive.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    from huggingface_hub import hf_hub_download  # imported lazily: not needed in CI

    path = hf_hub_download(repo, archive, repo_type="dataset", revision=revision)
    member = f"./{language}_{split}.jsonl"
    with tarfile.open(path, "r:bz2") as tar:
        handle = tar.extractfile(member)
        if handle is None:
            raise FileNotFoundError(f"{member} not found in {path}")
        return [json.loads(line) for line in handle.read().decode("utf-8").splitlines() if line]


def sample_examples(
    examples: list[dict[str, Any]], max_samples: int | None, seed: int
) -> list[dict[str, Any]]:
    """Fixed random subset of ``max_samples`` examples (original order kept); all if None."""
    if max_samples is None or max_samples >= len(examples):
        return list(examples)
    indices = sorted(random.Random(seed).sample(range(len(examples)), max_samples))
    return [examples[i] for i in indices]
