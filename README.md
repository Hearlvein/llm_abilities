# LLM addition study

Minimal codebase: one shared Python module, one generation notebook, one analysis
notebook, and the collected data.

## Layout

```text
study.py                 shared data, prompt, scoring, and generation functions
metrics.py               four metric functions (exact match, digit accuracy, edit similarity, gold log-prob per digit)
study.json               model registry and generation settings
run.ipynb                generate answers and gold token log-probabilities
analysis.ipynb           integrity checks, scoring, summary table, six figures
requirements.txt         analysis dependencies
prompts/zero_shot.txt    exact zero-shot prompt template
prompts/four_shot.txt    four fixed examples per digit length + prompt
figures/                 PNG figures written by analysis.ipynb
data/
  questions.csv          frozen canonical 800-question set (coverage reference)
  qwen/
    qwen2.5-0.5b-answers.csv
    qwen2.5-0.5b-gold-tokens.csv
    qwen2.5-1.5b-answers.csv
    qwen2.5-1.5b-gold-tokens.csv
    qwen2.5-3b-answers.csv
    qwen2.5-3b-gold-tokens.csv
    qwen2.5-7b-answers.csv
    qwen2.5-7b-gold-tokens.csv
  pythia/
    pythia-160m-answers.csv
    pythia-160m-gold-tokens.csv
    pythia-410m-answers.csv
    pythia-410m-gold-tokens.csv
    pythia-1b-answers.csv
    pythia-1b-gold-tokens.csv
    pythia-1.4b-answers.csv
    pythia-1.4b-gold-tokens.csv
    pythia-2.8b-answers.csv
    pythia-2.8b-gold-tokens.csv
    pythia-6.9b-answers.csv
    pythia-6.9b-gold-tokens.csv
    pythia-12b-answers.csv
    pythia-12b-gold-tokens.csv
```

Each model has the same two CSV files in its family folder. `data/questions.csv`
is the 800-question coverage reference (100 per digit length 2/3/4/5/6/8/10/12).

## Data format

`<model>-answers.csv` (one row per question × condition):

- `model, family, checkpoint, params_b`
- `task_id, condition, n, a, b, gold`
- `prompt_variant, prompt, raw`
- `decoding, max_new_tokens, dtype, gold_logprob_sum, quant`

`<model>-gold-tokens.csv` (one row per teacher-forced gold token):

- `model, task_id, condition, token_index, token, logprob`

`condition` is `zero_shot` or `four_shot`. `raw` is the untouched generated
continuation (cut at the first line boundary). Gold token log-probabilities are
teacher-forced for `" " + gold + "\n"` conditioned on the prompt.

## Setup

Analysis (no model runtime):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` is intentionally analysis-only; install a platform-matching torch build for generation.

## Generate

Open `run.ipynb`, set `MODELS` (model names from `study.json`), then run the notebook.
It is currently set to `["qwen2.5-7b"]`; set `MODELS = []` for a safe no-op.

- Existing rows are skipped by `(condition, task_id)` unless `OVERWRITE = True`.
- New rows are written atomically to the model's family folder after each item, so a
  run can be resumed.
- The notebook prints coverage and missing gold-token checks after writing.
- `pythia-6.9b` uses the default fp16 PyTorch path; `pythia-12b` and `qwen2.5-7b`
  use an MLX int8 weight-only conversion (`quant: int8-mlx` in `study.json`), because
  fp16 weights do not fit in this host's unified memory. The conversion is cached
  outside the repo under `~/.cache/llm_abilities/mlx/`.

## Analyze

```bash
jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

`analysis.ipynb` loads all CSVs from `data/qwen/` and `data/pythia/`, checks
coverage/schema/prompts against `data/questions.csv`, computes item-level scores,
shows the summary table, renders the six figures inline, and saves them as PNGs to
`figures/`. It needs no model runtime.

## Definitions

- **Prediction:** stop at the first actual newline or literal `\n`; prefer an explicit
  answer marker, else the value after the last `=`, else a leading standalone number,
  else the last standalone number; an unfinished `+` expression yields no number.
- **Normalization:** remove commas/whitespace, strip a leading `+`, remove leading
  zeros while keeping `-`. Missing predictions score zero on exact match, digit
  accuracy, and edit similarity.
- **Metrics:** exact match; right-aligned digit accuracy over the longer canonical
  numeric string; edit similarity `1 - Levenshtein / max_len`; gold log-probability
  per digit from digit-containing gold tokens (terminator excluded).
- **Parseability split:** `parseable` means the parser returned a numeric prediction.
  `accuracy | parseable` is exact match over parseable rows only; overall exact match
  counts unparseable rows as incorrect. Both are reported with `n_items`.
- **Gold log-prob split:** per-digit mean log-probability of the first
  digit-containing gold token vs. remaining digit-containing gold tokens
  (`sum logprob / digit count` in each part; terminator excluded). Rows where the
  gold answer is a single digit token have no remaining-digit value (`n_defined` is
  reported).
- **Answer types:** priority `no_number`, `correct`, `copied_operand`, `wrong_number`.
- **Carries:** recomputed from `a` and `b` as columns with a carry-out.
- **Intervals:** percentile bootstrap over items within each model × prompt × digit
  length (`BOOTSTRAP_SEED = 20261222`, `BOOTSTRAP_RESAMPLES = 2000`); `n_items` is
  always shown.

## Limitations / claim guardrails

- Qwen has 4 checkpoints (0.5B/1.5B/3B/7B) and Pythia has 7: treat within-family
  size trends as descriptive/pilot evidence only; do not make emergence or
  scaling-law claims.
- `pythia-12b` and `qwen2.5-7b` are int8-quantized via MLX while all other models
  are fp16; treat comparisons involving them as including a quantization
  difference. On 20-item controls (`pythia-2.8b`, `qwen2.5-3b`) the MLX int8 path
  reproduced all 20 raw answers exactly in each case, with mean gold-logprob-sum
  differences of 0.022 and 0.030 respectively.
- Gold log-probabilities are comparable only within the same family and digit length
  (fixed prompt/answer form); do not compare log-prob values across families or
  across *n*. The first-vs-remaining digit-token split is also tokenizer-dependent.
- 1,902 rows have no parseable numeric prediction (all Pythia) and score 0 on exact
  match / digit accuracy / edit similarity by design; most are Pythia format
  failures (unfinished `a+b` / prose). Parseability is reported alongside accuracy.
- The corrected extractor differs from the archived pilot extraction rule on a small
  subset of rows (the old rule took the first integer; the current rule handles
  answer markers / last `=` / unfinished `+` expressions). Parser tests document the
  intended behavior; answer labels are not byte-identical to the original pilot.
- Figures and summary rows are within-family comparisons at fixed *n* unless stated
  otherwise.

