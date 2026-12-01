"""Summarization backends behind one interface: an instruction LLM or a seq2seq model.

Both expose ``count_tokens(text)`` (used for chunking) and ``generate(text, stage)``, where
``stage`` says what the text is (see :data:`STAGES`). Prompts only apply to the chat
backend; a seq2seq summarizer receives the text as-is. Settings come from the ``model``,
``prompts`` and ``generation`` sections of ``configs/summarization*.yaml``.
"""

from __future__ import annotations

import re
from typing import Any, Literal, Protocol

Stage = Literal["single", "chunk", "combine"]
# single:  the whole transcript fits in one chunk
# chunk:   one part of a longer transcript
# combine: partial summaries to be merged into one summary
STAGES: tuple[Stage, ...] = ("single", "chunk", "combine")

# Some chat templates leave an empty reasoning block in the output even in non-thinking mode.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class Summarizer(Protocol):
    """What the map-reduce driver needs from a model."""

    def count_tokens(self, text: str) -> int:
        """Number of model tokens in ``text`` (without prompt or special tokens)."""
        ...

    def generate(self, text: str, stage: Stage) -> str:
        """Summarize ``text``; ``stage`` selects the prompt."""
        ...


def resolve_device(device: str) -> str:
    """``auto`` -> ``cuda`` when available, else ``cpu``; other values are returned as-is."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(dtype: str, device: str) -> Any:
    """Map a config dtype name to a torch dtype.

    ``auto``: bfloat16 on GPUs that support it, float16 on other GPUs (e.g. T4), float32 on
    CPU (16-bit matrix multiplication is slow on most CPUs).
    """
    import torch

    if dtype == "auto":
        if device.startswith("cuda"):
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    return getattr(torch, dtype)


def strip_reasoning(text: str) -> str:
    """Remove ``<think>...</think>`` blocks and surrounding whitespace."""
    return _THINK_RE.sub("", text).strip()


def build_messages(text: str, stage: Stage, prompts: dict[str, str]) -> list[dict[str, str]]:
    """Chat messages for ``stage``: optional system prompt, then the stage prompt with
    ``{text}`` replaced by the input."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {STAGES}")
    template = prompts[stage]
    if "{text}" not in template:
        raise ValueError(f"Prompt {stage!r} must contain the {{text}} placeholder")
    messages = []
    if prompts.get("system"):
        messages.append({"role": "system", "content": prompts["system"]})
    # str.replace, not str.format: transcripts may contain braces.
    messages.append({"role": "user", "content": template.replace("{text}", text)})
    return messages


class ChatSummarizer:
    """Instruction-tuned causal LM (e.g. ``Qwen/Qwen3.5-2B``) prompted per stage."""

    def __init__(
        self,
        model_cfg: dict[str, Any],
        prompts: dict[str, str],
        generation: dict[str, Any],
        device: str = "auto",
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = resolve_device(device)
        self.prompts = prompts
        self.generation = generation
        self.chat_template_kwargs = model_cfg.get("chat_template_kwargs") or {}
        revision = model_cfg.get("revision")
        self.tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"], revision=revision)
        # The text-only class: for Qwen3.5 this skips the vision encoder weights.
        self.model = AutoModelForCausalLM.from_pretrained(
            model_cfg["name"],
            revision=revision,
            dtype=resolve_dtype(model_cfg.get("dtype", "auto"), self.device),
        ).to(self.device)
        self.model.eval()

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False).input_ids)

    def generate(self, text: str, stage: Stage) -> str:
        import torch

        inputs = self.tokenizer.apply_chat_template(
            build_messages(text, stage, self.prompts),
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            **self.chat_template_kwargs,
        ).to(self.device)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, pad_token_id=self.tokenizer.pad_token_id, **self.generation
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return strip_reasoning(self.tokenizer.decode(new_tokens, skip_special_tokens=True))


class Seq2SeqSummarizer:
    """Encoder-decoder summarizer (e.g. ``ozcangundes/mt5-small-turkish-summarization``).

    The ``stage`` is ignored: the model was trained on plain article -> summary pairs.
    """

    def __init__(
        self, model_cfg: dict[str, Any], generation: dict[str, Any], device: str = "auto"
    ) -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.device = resolve_device(device)
        self.generation = generation
        self.max_source_tokens = model_cfg["max_source_tokens"]
        revision = model_cfg.get("revision")
        self.tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"], revision=revision)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_cfg["name"],
            revision=revision,
            dtype=resolve_dtype(model_cfg.get("dtype", "auto"), self.device),
        ).to(self.device)
        self.model.eval()

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False).input_ids)

    def generate(self, text: str, stage: Stage) -> str:
        import torch

        inputs = self.tokenizer(
            text, max_length=self.max_source_tokens, truncation=True, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, **self.generation)
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()


def load_summarizer(config: dict[str, Any]) -> Summarizer:
    """Build the backend named by ``config["model"]["type"]`` (``chat`` or ``seq2seq``)."""
    model_cfg = config["model"]
    device = config.get("device", "auto")
    generation = config.get("generation") or {}
    kind = model_cfg.get("type")
    if kind == "chat":
        return ChatSummarizer(model_cfg, config["prompts"], generation, device)
    if kind == "seq2seq":
        return Seq2SeqSummarizer(model_cfg, generation, device)
    raise ValueError(f"model.type must be 'chat' or 'seq2seq', got {kind!r}")
