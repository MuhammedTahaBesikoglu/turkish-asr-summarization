# Summarization

Modules: `src/summarization/chunking.py` · Tests: `tests/test_chunking.py`

Stage 7 summarizes ASR transcripts. Transcripts of meetings, podcasts or lectures are
longer than a summarization model's useful input, so they are split into chunks, each chunk
is summarized, and the partial summaries are summarized again (map-reduce).

**Status:** chunking is done; the summarization models, the map-reduce driver and the
evaluation are in progress.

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
  non-thinking mode is the default for the 2B model. At ~4.5 GB in 16-bit it is small
  enough to run next to Whisper on a CPU Space.
- **Baseline: `ozcangundes/mt5-small-turkish-summarization`**, a Turkish-specific model.
- Turkish quality is measured, not assumed from the model cards (see *Evaluation*).
- Not used: `mukayese/mbart-large-*` and `savasy/mt5-mlsum-*` (no license on the card),
  `csebuetnlp/mT5_multilingual_XLSum` (CC-BY-NC-SA), `google/gemma-4-E2B-it` (Apache-2.0,
  but 5.1B parameters with embeddings, ~10 GB in 16-bit; too heavy for a CPU demo next to
  Whisper), Llama 3.2 (Turkish is not among its supported languages), Turkish 8–9B models
  (too large for the demo hardware).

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

### Limitations

- A sentence starting with a digit is not split off (`Gitti. 3. madde …` stays one
  sentence), because `3.` may be a Turkish ordinal. Abbreviations followed by an uppercase
  name (`Dr. Ahmet`) are split. Both only make chunks slightly uneven; no text is lost.
- Splitting depends on Whisper's punctuation. Without it, chunks are plain word windows and
  may cut a sentence in half.
