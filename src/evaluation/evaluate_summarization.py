"""Score a summarizer on Turkish XL-Sum with Turkish-aware ROUGE.

The summarizer runs through the same map-reduce path as for transcripts
(:func:`src.summarization.summarize.summarize_with_config`); only the prompts and generation
settings are adapted to XL-Sum's one-sentence summaries via ``summarizer_overrides``.

Usage:
    python -m src.evaluation.evaluate_summarization --config configs/eval_summarization_mt5.yaml
    python -m src.evaluation.evaluate_summarization --config configs/eval_summarization.yaml \\
        --set data.max_samples=5 --set output.dir=/tmp/smoke

Outputs (in ``output.dir``):
    predictions.csv  one row per article: id, url, prediction, chunks, rounds, seconds, ROUGE F1
                     (article and reference texts are not written: CC-BY-NC-SA; join on id)
    metrics.json     mean ROUGE-1/2/L, lengths, run time, hardware, versions, config
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from typing import Any

from src.config import apply_overrides, deep_merge, load_config, resolve_path
from src.data.xlsum import load_xlsum, sample_examples
from src.evaluation.rouge import ROUGE_TYPES, rouge_scores
from src.run_info import git_commit, library_versions
from src.summarization.models import load_summarizer
from src.summarization.summarize import summarize_with_config

_VERSIONED = ["torch", "transformers", "rouge-score", "sentencepiece", "huggingface-hub"]


def build_summarizer_config(config: dict[str, Any]) -> dict[str, Any]:
    """The summarizer config named in ``config`` with ``summarizer_overrides`` merged in."""
    base = load_config(resolve_path(config["summarizer_config"]))
    return deep_merge(base, config.get("summarizer_overrides") or {})


def runtime_info(device: str) -> dict[str, Any]:
    """Device name and peak GPU memory (GiB) of the run."""
    import torch

    on_gpu = device.startswith("cuda")
    return {
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if on_gpu else None,
        "peak_gpu_memory_gib": (
            round(torch.cuda.max_memory_allocated() / 1024**3, 2) if on_gpu else None
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a summarizer on Turkish XL-Sum.")
    parser.add_argument("--config", required=True, help="configs/eval_summarization*.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    config = apply_overrides(load_config(args.config), args.overrides)
    data_cfg = config["data"]
    sum_config = build_summarizer_config(config)

    examples = load_xlsum(
        data_cfg["repo"], data_cfg["revision"], data_cfg["archive"], data_cfg["split"]
    )
    split_size = len(examples)
    examples = sample_examples(examples, data_cfg["max_samples"], data_cfg["seed"])
    print(f"{sum_config['model']['name']} on XL-Sum tr {data_cfg['split']}: {len(examples)}")

    from tqdm.auto import tqdm

    summarizer = load_summarizer(sum_config)
    rows = []
    start = time.perf_counter()
    for example in tqdm(examples, desc="summarize", unit="article"):
        t0 = time.perf_counter()
        result = summarize_with_config(example["text"], summarizer, sum_config)
        rows.append(
            {
                "id": example["id"],
                "url": example["url"],
                "prediction": result.summary,
                "chunks": len(result.chunks),
                "rounds": len(result.rounds),
                "seconds": round(time.perf_counter() - t0, 2),
            }
        )
    seconds = time.perf_counter() - start

    references = [e["summary"] for e in examples]
    predictions = [r["prediction"] for r in rows]
    scores = rouge_scores(references, predictions)
    for row, per_example in zip(rows, scores.pop("per_example"), strict=True):
        row.update({t: round(per_example[t], 2) for t in ROUGE_TYPES})

    out_dir = resolve_path(config["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def words(texts: list[str]) -> float:
        return round(statistics.mean(len(t.split()) for t in texts), 1)

    report = {
        "model": sum_config["model"]["name"],
        "model_revision": sum_config["model"].get("revision"),
        "dataset": f"{data_cfg['repo']}@{data_cfg['revision'][:7]} turkish {data_cfg['split']}",
        "num_examples": len(examples),
        "split_size": split_size,
        "is_full_split": len(examples) == split_size,
        "rouge": scores,
        "mean_words": {"reference": words(references), "prediction": words(predictions)},
        "empty_predictions": sum(not p.strip() for p in predictions),
        "multi_chunk_examples": sum(r["chunks"] > 1 for r in rows),
        "runtime": {
            **runtime_info(getattr(summarizer, "device", "cpu")),
            "seconds": round(seconds, 1),
            "seconds_per_example": round(seconds / len(examples), 2),
        },
        "versions": library_versions(_VERSIONED),
        "git_commit": git_commit(),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": config,
        "summarizer_config": sum_config,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        "ROUGE F1  "
        + "  ".join(f"{t} {scores[t]['f1']:.2f}" for t in ROUGE_TYPES)
        + f"  ({seconds / len(examples):.1f} s/article)"
    )
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
