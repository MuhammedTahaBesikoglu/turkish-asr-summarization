# Summarization

Modules: `src/summarization/chunking.py`, `src/summarization/models.py`,
`src/summarization/summarize.py` · Configs: `configs/summarization.yaml`,
`configs/summarization_mt5.yaml` · Evaluation: `src/evaluation/evaluate_summarization.py`,
`src/evaluation/rouge.py`, `src/data/xlsum.py`, `configs/eval_summarization*.yaml` ·
Tests: `tests/test_chunking.py`, `tests/test_summarize.py`, `tests/test_rouge.py`,
`tests/test_xlsum.py`

Stage 7 summarizes ASR transcripts. Transcripts of meetings, podcasts or lectures are
longer than a summarization model's useful input, so they are split into chunks, each chunk
is summarized, and the partial summaries are summarized again (map-reduce).

**Status:** chunking, both backends, the map-reduce driver and the evaluation script work.
The mT5 baseline has been evaluated; the main model's ROUGE is **TBD** (needs a GPU run). The main model is not final: a ~2B LLM is
too slow on CPU for the demo (see *Limitations*).

## Running

```bash
# Main model (instruction LLM). On a 4 GB GPU use --set device=cpu.
python -m src.summarization.summarize --config configs/summarization.yaml \
    --input transcript.txt --output summary.json
# Baseline (mT5-small, Turkish news)
python -m src.summarization.summarize --config configs/summarization_mt5.yaml \
    --input transcript.txt
```

- Input: a UTF-8 text file (the transcript). Output: the summary on stdout; with
  `--output`, a JSON file with `summary`, `chunks`, `rounds` (partial summaries per round),
  `seconds` and the config.
- `--set key.subkey=value` overrides any config key (e.g. `--set device=cpu`,
  `--set chunking.max_input_tokens=1000`).

From Python:

```python
from src.config import load_config
from src.summarization.models import load_summarizer
from src.summarization.summarize import summarize_with_config

config = load_config("configs/summarization.yaml")
summarizer = load_summarizer(config)  # loads the model once
result = summarize_with_config(transcript, summarizer, config)
print(result.summary)
```

## Map-reduce

1. `chunk_text` splits the transcript (see *Chunking*). If it fits in one chunk, the model is
   called once with the `single` prompt.
2. Otherwise every chunk is summarized with the `chunk` prompt (round 0).
3. The partial summaries are grouped with `pack` (blank line between them) into pieces that
   fit `max_input_tokens`. One piece left → final call with the `combine` prompt. Several →
   each piece is summarized with `combine` and step 3 repeats.
4. It stops with an error if the partial summaries stop getting shorter or after
   `chunking.max_rounds` rounds, instead of looping.

## Backends

Both implement `count_tokens(text)` and `generate(text, stage)` (`stage` ∈ `single`,
`chunk`, `combine`), so the driver and the tests do not depend on the model.

- `ChatSummarizer` (`model.type: chat`): loads the model with `AutoModelForCausalLM` (for
  Qwen3.5 this is the text-only `Qwen3_5ForCausalLM`; the vision encoder is not loaded),
  applies the chat template with `chat_template_kwargs` (`enable_thinking: false`) and the
  stage prompt, and decodes only the new tokens. Any `<think>…</think>` block is removed.
- `Seq2SeqSummarizer` (`model.type: seq2seq`): plain text in, summary out; inputs longer
  than `model.max_source_tokens` are truncated (chunking keeps them below it).
- `dtype: auto`: bfloat16 on GPUs that support it, float16 on others (T4), float32 on CPU.

## Configuration

| Key | `summarization.yaml` | `summarization_mt5.yaml` | Notes |
|---|---|---|---|
| `model.type` | `chat` | `seq2seq` | |
| `model.name` / `revision` | `Qwen/Qwen3.5-2B` @ `15852e8` | `ozcangundes/mt5-small-turkish-summarization` @ `817e701` | Revisions pinned |
| `model.dtype` | `auto` | `float32` | mT5 is unstable in fp16 |
| `model.max_source_tokens` | – | 784 | Training input length (model card) |
| `device` | `auto` | `auto` | `cuda` if available |
| `chunking.max_input_tokens` | 1500 | 760 | Transcript tokens per call, prompt excluded |
| `chunking.overlap_sentences` | 1 | 1 | |
| `chunking.max_rounds` | 4 | 4 | |
| `prompts.system/single/chunk/combine` | Turkish prompts | – | `{text}` is replaced by the input |
| `generation` | greedy, `max_new_tokens` 384, `repetition_penalty` 1.05 | model card: 2 beams, `max_length` 120, `repetition_penalty` 2.5, `length_penalty` 2.0 | Passed to `generate()` |

The prompts tell the model that the text is an automatic transcript that may contain
recognition errors, ask for 3–6 bullet points with the main topics and decisions, and
forbid adding information that is not in the text.

## Model choice

Candidates were checked on the Hugging Face Hub (existence, license, Turkish support) before
any code was written:

| Model | Type | Size | License | Turkish |
|---|---|---|---|---|
| `Qwen/Qwen3.5-2B` | Multilingual instruction LLM | 2.27B | Apache-2.0 | Card claims 201 languages; Turkish not named explicitly |
| `ozcangundes/mt5-small-turkish-summarization` | mT5 fine-tuned on MLSUM (Turkish news) | ~300M | MIT | Turkish only |

- **Main model: `Qwen/Qwen3.5-2B`.** The Turkish mT5 summarizers were trained on news
  articles with at most 784 input tokens; our input is spoken language. An instruction model
  can be told what kind of text it gets and what format the summary should have. Its
  non-thinking mode is the default for the 2B model. At ~4.5 GB in 16-bit it fits next to
  Whisper in memory; its CPU speed is a problem (see *Limitations*).
- **Baseline: `ozcangundes/mt5-small-turkish-summarization`**, a Turkish-specific model.
- Turkish quality is measured, not assumed from the model cards (see *Evaluation*).
- Not used: `mukayese/mbart-large-*` and `savasy/mt5-mlsum-*` (no license on the card),
  `csebuetnlp/mT5_multilingual_XLSum` (CC-BY-NC-SA), `google/gemma-4-E2B-it` (Apache-2.0,
  but 5.1B parameters with embeddings, ~10 GB in 16-bit; too heavy for a CPU demo next to
  Whisper), Llama 3.2 (Turkish is not among its supported languages), Turkish 8–9B models
  (too large for the demo hardware).

## Evaluation

There is no public Turkish dataset of spoken transcripts with reference summaries, so the
summarizers are compared with ROUGE on **XL-Sum Turkish** (BBC Türkçe news,
`csebuetnlp/xlsum` pinned at `30fece4`, CC-BY-NC-SA 4.0): a fixed random subset of 200 of
the 3,397 `test` articles (`seed` 42). Prompts may only be tuned on `val`.

```bash
python -m src.evaluation.evaluate_summarization --config configs/eval_summarization_mt5.yaml
python -m src.evaluation.evaluate_summarization --config configs/eval_summarization.yaml
# quick check: --set data.split=val --set data.max_samples=5 --set output.dir=/tmp/smoke
```

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | s/article | Hardware |
|---|---|---|---|---|---|
| `ozcangundes/mt5-small-turkish-summarization` | 11.37 | 3.20 | 10.18 | 3.65 | RTX 3050 Ti Laptop (4 GB) |
| `Qwen/Qwen3.5-2B` | TBD | TBD | TBD | TBD | TBD |

- `src/data/xlsum.py`: the Hub repository only has a loading script, which `datasets` 5.x
  does not run, so `load_xlsum` downloads `data/turkish_XLSum_v2.0.tar.bz2` at the pinned
  revision with `hf_hub_download` and reads `turkish_<split>.jsonl` from it.
- Each article goes through the same `summarize_with_config` path as a transcript (chunking
  and map-reduce included; the articles are 282 words long in the median of `val`). Only
  `summarizer_overrides` differ: XL-Sum references are one sentence (median 20 words), so
  the LLM gets news prompts asking for one sentence of at most 30 words and
  `max_new_tokens` 128. mT5 uses its model-card settings unchanged.
- **Turkish ROUGE** (`src/evaluation/rouge.py`): `rouge_score`'s default tokenizer keeps
  only `[a-z0-9]` after `str.lower()`, so `ışık` and `şık` both become `["k"]` and score
  ROUGE-1 = 1.0 (checked in `tests/test_rouge.py`). `TurkishTokenizer` uses
  `normalize_text` (Turkish lowercasing, punctuation and apostrophes removed) with numbers
  kept as digits. No stemming. Reported values are mean precision/recall/F1 in %.
- Outputs (`output.dir`): `predictions.csv` (`id, url, prediction, chunks, rounds, seconds,
  rouge1, rouge2, rougeL`; article and reference texts are not written because of the
  license, join on `id`) and `metrics.json` (mean ROUGE, mean lengths, empty predictions,
  multi-chunk articles, run time, GPU, peak memory, versions, git commit, both configs).
- Source: `results/summarization/mt5-small-xlsum/metrics.json` (commit `8f2f448`). 74 of the
  200 articles needed more than one chunk; their mean ROUGE-1 F1 is 9.33 vs 12.58 for
  single-chunk articles (from `predictions.csv`). The baseline's summaries often name the
  wrong country or person and repeat phrases.
- XL-Sum is news, not speech: the scores compare the models' Turkish summarization, not the
  quality on transcripts. mT5 was trained on Turkish news (MLSUM), which favours it here.

## Chunking

```python
from src.summarization.chunking import chunk_text

chunks = chunk_text(transcript, max_tokens=1500, count_tokens=count, overlap_sentences=1)
```

- `count_tokens` is any `str -> int` function; in the pipeline it is the summarization
  model's tokenizer, in the tests a word count. The module is pure standard library.
- `split_sentences(text)`: splits after `.`, `!`, `?` or `…` (closing quotes and brackets
  stay with the sentence) when the next sentence starts with an uppercase letter (Turkish
  `Ç Ğ İ Ö Ş Ü` included) or an opening quote/bracket.
- `split_long_sentence(...)`: a sentence over the budget is cut into word windows. This is
  the fallback for transcripts without punctuation, which arrive as one long "sentence".
- `pack(units, ...)`: greedily joins consecutive units while the joined text fits
  `max_tokens`; optionally repeats the last `overlap` units at the start of the next piece
  (dropped when they do not fit). The map-reduce step also uses it to group partial
  summaries.
- `chunk_text(...)` = `split_sentences` → `split_long_sentence` → `pack`. Each chunk fits the
  budget except when a single word exceeds it.

## Limitations

- A sentence starting with a digit is not split off (`Gitti. 3. madde …` stays one
  sentence), because `3.` may be a Turkish ordinal. Abbreviations followed by an uppercase
  name (`Dr. Ahmet`) are split. Both only make chunks slightly uneven; no text is lost.
- Splitting depends on Whisper's punctuation. Without it, chunks are plain word windows and
  may cut a sentence in half.
- **CPU speed of ~2B LLMs.** Local functional checks (16-thread laptop CPU, float32,
  transformers, greedy) on one XL-Sum `val` article of 790 words (2 chunks, 3 model calls,
  transcript prompts): `Qwen/Qwen3.5-2B` took 493 s, `Qwen/Qwen3-1.7B` (standard attention)
  556 s. So the cost is generic CPU decoding of a ~2B model, not Qwen3.5's Gated DeltaNet
  layers (transformers warns that their fast kernels are GPU-only). These are single runs,
  not benchmarks, but either is far too slow for an interactive CPU demo; the deployment
  option is still open.
- Greedy decoding with a 2B model can produce statements that contradict the source; the
  output is an aid, not a faithful record.
