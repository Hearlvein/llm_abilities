# Emergent abilities pilot: multi-digit addition

A small pilot asking whether exact-match grading turns smooth progress in multi-digit
addition into a sudden jump as models grow, and whether continuous metrics tell a
different story. This document reports the current `rocm-pilot-v2` run first; the
original `rocm-pilot-v1` narrative is kept below under **v1 (archived)**.

**Status:** Executed v2 pilot on two model families on an 8 GB Strix Halo ROCm host:
Qwen2.5 (0.5B, 1.5B, 3B) and Pythia (160m, 410m, 1b, 1.4b, 2.8b), 100 items per digit
length per condition, fixed 40-token generation cap, and four headline metrics. Qwen 7B
and Pythia 6.9B were not run (fp16 does not fit in 8.57 GB). The teammate's
hand-labelled v1 CSVs are the primary human-label evidence; v2 human columns are blank by
design.

## v2 (current)

### 1. Question and hypotheses

**Question.** Does exact-match grading make smooth progress on multi-digit addition look
like a sudden jump as model scale grows, and do continuous metrics tell a different
story? Compare zero-shot and four-shot prompting across two model families.

- **H1 (grading artifact).** Exact match shows a sharper transition across scale than
  digit accuracy, gold-answer log-prob per digit, and normalized digit edit distance.
- **H2 (prompt robustness).** The exact-vs-continuous gap persists under four-shot prompting.

**Refutation criteria (unchanged).** H1 is refuted if a continuous metric shows a step of
comparable sharpness at the same scale, or if exact match is as smooth as the continuous
metrics. H2 is refuted if four-shot prompting removes the gap.

### 2. How to run

From the repository root, using the environment actually verified here (Python 3.12.13):

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Optional: copy `.env.example` to `.env` and set `HF_TOKEN=`. Notebooks read `.env`
without printing the token. The executed environment was `torch 2.14.1+rocm7.2`,
`transformers 5.27.1`, device `AMD Radeon Graphics`, dtype
`float16`, `accelerate=True`, `bitsandbytes=False`; bf16 aborts on this ROCm host, so
fp16 is used.

Run notebooks in order:

```bash
jupyter nbconvert --to notebook --execute --inplace 01_data.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_run.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_analysis.ipynb
```

Notebook 02 resumes from existing rows with the same `run_id` and refuses rows from a
different run. New v2 output files are guarded (existing files kept or must be
byte-identical; never silently overwritten). Archived v1 results/data are read-only.

### 3. Data and metrics

- Pilot: 800 items; full: 800; few-shot: 32. Digit lengths are 2, 3, 4, 5, 6, 8, 10, 12,
  with 100 pilot items and 4 few-shot examples per length. All 1,011 v1 pairs are excluded.
- Main sweep: 8 active models × 8 lengths × 2 conditions × 100 items = 12,800 rows.
- Generation: greedy, batch size 1, `max_new_tokens = 40`, stop at first newline.
- Fixed extractor: first line; integer after last `=`; plus-only echoes are
  `format_failure`; commas removed; otherwise the first integer.
- **Exactly four headline metrics:** exact match; digit accuracy aligned from the least
  significant digit; gold-answer log-prob per digit (terminator log-prob reported
  separately in `results/diagnostics/logprob_v1_decomposition.csv`); and normalized edit distance
  `1 - Levenshtein(pred_digits, gold_digits) / max(len)`.

### 4. Results

All numbers below come from `results/metrics_by_group.csv`, `results/summary.json`, and
other v2 CSVs written by notebook 03. Ranges are across active models in each family;
95% bootstrap intervals are in `results/metrics_by_group.csv`.

**Zero-shot metric ranges by digit length (min–max model mean within family)**

| family | n | models | exact match | digit accuracy | log-prob / digit | edit sim |
|---|---|---|---|---|---|---|
| qwen2.5 | 2 | 100 | 0.980–1.000 | 0.988–1.000 | -0.177–-0.034 | 0.988–1.000 |
| qwen2.5 | 3 | 100 | 0.920–0.990 | 0.975–0.993 | -0.175–-0.085 | 0.975–0.993 |
| qwen2.5 | 4 | 100 | 0.780–0.910 | 0.925–0.956 | -0.232–-0.110 | 0.925–0.956 |
| qwen2.5 | 5 | 100 | 0.650–0.890 | 0.896–0.963 | -0.314–-0.092 | 0.897–0.963 |
| qwen2.5 | 6 | 100 | 0.170–0.860 | 0.758–0.962 | -0.792–-0.084 | 0.761–0.962 |
| qwen2.5 | 8 | 100 | 0.070–0.830 | 0.583–0.968 | -1.254–-0.084 | 0.599–0.968 |
| qwen2.5 | 10 | 100 | 0.000–0.570 | 0.464–0.876 | -1.330–-0.218 | 0.526–0.879 |
| qwen2.5 | 12 | 100 | 0.010–0.180 | 0.282–0.802 | -1.633–-0.487 | 0.307–0.815 |
| pythia | 2 | 100 | 0.000–0.400 | 0.015–0.540 | -3.523–-2.073 | 0.015–0.543 |
| pythia | 3 | 100 | 0.000–0.070 | 0.003–0.412 | -3.386–-2.556 | 0.003–0.417 |
| pythia | 4 | 100 | 0.000–0.000 | 0.011–0.140 | -3.125–-2.539 | 0.021–0.168 |
| pythia | 5 | 100 | 0.000–0.000 | 0.004–0.072 | -2.991–-2.591 | 0.009–0.109 |
| pythia | 6 | 100 | 0.000–0.000 | 0.005–0.064 | -2.870–-2.558 | 0.007–0.094 |
| pythia | 8 | 100 | 0.000–0.000 | 0.003–0.092 | -2.816–-2.423 | 0.006–0.141 |
| pythia | 10 | 100 | 0.000–0.000 | 0.005–0.084 | -2.749–-2.404 | 0.014–0.140 |
| pythia | 12 | 100 | 0.000–0.000 | 0.005–0.098 | -2.698–-2.428 | 0.007–0.147 |

**Four-shot metric ranges by digit length (min–max model mean within family)**

| family | n | models | exact match | digit accuracy | log-prob / digit | edit sim |
|---|---|---|---|---|---|---|
| qwen2.5 | 2 | 100 | 1.000–1.000 | 1.000–1.000 | -0.032–-0.001 | 1.000–1.000 |
| qwen2.5 | 3 | 100 | 0.960–0.990 | 0.988–0.993 | -0.073–-0.009 | 0.988–0.993 |
| qwen2.5 | 4 | 100 | 0.840–0.950 | 0.912–0.980 | -0.159–-0.040 | 0.912–0.980 |
| qwen2.5 | 5 | 100 | 0.760–0.920 | 0.938–0.967 | -0.121–-0.030 | 0.938–0.967 |
| qwen2.5 | 6 | 100 | 0.710–0.850 | 0.889–0.965 | -0.173–-0.045 | 0.889–0.965 |
| qwen2.5 | 8 | 100 | 0.240–0.910 | 0.806–0.977 | -0.515–-0.034 | 0.825–0.977 |
| qwen2.5 | 10 | 100 | 0.100–0.870 | 0.666–0.978 | -0.653–-0.030 | 0.741–0.978 |
| qwen2.5 | 12 | 100 | 0.050–0.770 | 0.555–0.967 | -0.886–-0.050 | 0.679–0.967 |
| pythia | 2 | 100 | 0.010–0.540 | 0.188–0.763 | -2.179–-0.498 | 0.198–0.763 |
| pythia | 3 | 100 | 0.000–0.020 | 0.077–0.258 | -2.331–-1.824 | 0.115–0.270 |
| pythia | 4 | 100 | 0.000–0.000 | 0.123–0.291 | -2.324–-1.849 | 0.191–0.306 |
| pythia | 5 | 100 | 0.000–0.000 | 0.086–0.334 | -2.336–-1.900 | 0.140–0.341 |
| pythia | 6 | 100 | 0.000–0.000 | 0.072–0.157 | -2.286–-2.113 | 0.118–0.195 |
| pythia | 8 | 100 | 0.000–0.000 | 0.076–0.165 | -2.331–-2.181 | 0.134–0.213 |
| pythia | 10 | 100 | 0.000–0.000 | 0.124–0.153 | -2.346–-2.208 | 0.175–0.200 |
| pythia | 12 | 100 | 0.000–0.000 | 0.107–0.153 | -2.405–-2.210 | 0.193–0.212 |

Figures:

![Zero-shot metrics vs model size](results/figures/fig1_metrics_vs_size.png)

![Zero-shot vs four-shot](results/figures/fig2_zero_vs_few.png)

![Exact match by difficulty](results/figures/fig3_exact_vs_n.png)

### 5. Human labels (primary) and auto-label comparison

The teammate-labelled v1 files under `results/archive/rocm-pilot-v1/` are read-only and
are the primary human evidence. They are read with `keep_default_na=False` so empty labels
are counted explicitly and strings such as `NONE` are not coerced. The v2 sample files
`results/extraction_check_v2.csv` and `results/failure_sample_v2.csv` keep their human
columns blank.

- Extraction agreement (human vs extractor): 0.600 on 40/40 labelled rows
  (95% Wilson 0.446–0.737); empty human labels: 0; disagreements: 16.
- Failure sample: 30/30 human-labelled rows; empty human categories: 0.
  Auto-vs-human row agreement (comparison only): 0.433.
- Suspicious `f001`/`f000` labels are reported in `results/diagnostics/v1_label_notes.csv` and were **not** corrected.

| v1 category | human (primary) | auto (comparison) | both on same row |
|---|---|---|---|
| carry | 6 | 10 | 6 |
| formatting | 13 | 0 | 0 |
| length | 1 | 8 | 1 |
| other | 10 | 12 | 6 |

### Alternative-template sensitivity

A small zero-shot sensitivity run uses the bare `a + b =` template on one model per family
and is excluded from headline metrics.

| family | main exact | alt exact | main edit sim | alt edit sim |
|---|---|---|---|---|
| qwen2.5 | 0.625 | 0.292 | 0.834 | 0.521 |
| pythia | 0.000 | 0.000 | 0.007 | 0.061 |

### 6. Verification

| Check | Status | Details |
|---|---|---|
| Data generator | pass |  |
| Extractor assertions | pass | cases=15; failed=0 |
| Tokenization round-trip | pass | rows=12848 |
| Teacher-forced identity | warn | qualifying_items=2863; mismatch_examples=2; limit=only items whose raw generation is exactly space+gold; newline tokens excluded; fp16 near-ties can flip teacher-forced argmax without changing generated text |
| Scorer vs generate (fp16) | pass | rows=16; max_abs_diff_lowp=0.31350135803222656; limit=same weights/tokenizer, different code path; fp16 near-ties possible so fp32 control is relevant |
| fp32 scorer control | pass | rows=16; max_abs_diff=8.189678192138672e-05; limit=smallest model in each active family; checks numerical noise, not a second model |
| fp16 vs 4-bit control | not_run | reason=bitsandbytes unavailable on this ROCm image; limit=no 4-bit control available |
| Batch control | pass | rows=20; same_raw_rate=1.0; same_extracted_count=20; limit=one model, 20 items; not a full decode-equivalence proof |
| v1 echo/cap recheck | pass | n_old_echoes=0; n_rechecked=0; limit=scanned archived v1 raw rows for prompt-echo pattern; v2 cap prevents the original truncation mode |
| Alternative-template sensitivity | pass | rows=48; models=pythia-160m,qwen2.5-0.5b; limit=small zero-shot sensitivity run only; excluded from headline metrics |
| v2 human extraction labels (blank) | pending | rows=40; limit=v2 sample left blank by design; v1 human labels used as primary evidence |

Notes: the two identity mismatches are fp16 teacher-forced argmax near-ties on rows whose
generated text was correct (`v2-n3-087` zero, `v2-n8-034` few, qwen2.5-0.5b); they are
recorded, not hidden. The scorer fp32 control shows the same argmax decisions with
max abs log-prob diff 0.000082. Raw rows
that were resumed/normalized had their stored `format_failure`/missing bookkeeping fields
recomputed to match the v2 extractor and row schema; raw/gold text was not changed.

### 7. AI log

Consequential AI-written pieces are listed here. The human sign-off column is blank.

| AI output | Independent check | Error found | Correction and recheck | Human sign-off |
|---|---|---|---|---|
| Data generator (01_data.ipynb) | Column-wise addition, duplicate/disjointness asserts, v1-pair exclusion | None in v2 run | Reused verified v2 data (`data/checks.json` pass) |  |
| Extractor + raw resume (02_run.ipynb / scripts) | 15 extractor assertions; raw rows validated against v2 extractor | Two resumed rows carried stale `format_failure`; 754 resumed rows missed `model_id`/`gold_logprob_sum`; 617 raw rows had notebook-vs-script format-flag mismatch | Recomputed flags/fields from raw text; all raw rows now pass validator (0 mismatches) |  |
| Generation/scoring (02_run.ipynb) | Identity, scorer-vs-generate, fp32 and batch controls | 2 fp16 identity argmax near-ties; qwen3b partial rows lost in an external rollback; one nbconvert kernel death | Recorded mismatches as warn; resumed append-only from missing keys; reran post-checks |  |
| Analysis exports (03_analysis.ipynb + guarded export) | Row counts against raw JSONL; run_id guard; 4-metric set | Notebook export cell omitted in patched copy; initial ordering/name bugs fixed | Regenerated guarded answer CSVs/samples and verified row counts/blank human cols |  |
| Human-label analysis | v1 CSVs read with `keep_default_na=False`; empty labels counted | Suspicious v1 `f001`/`f000` labels present | Preserved labels; reported in `results/diagnostics/v1_label_notes.csv` |  |
| README/verdict | All numbers traced to v2 CSV/JSON outputs | n/a | Two-part Pipeline/Design verdict; no unsupported H1 claim |  |

### 8. Changes since v1

- Fixed generation cap at `max_new_tokens = 40` with stop-at-newline; all v2 raw rows use `run_id = rocm-pilot-v2`.
- Fixed extractor: first line, integer after last `=`, plus-only echoes flagged `format_failure`, comma-formatted numbers handled; 15 assertions in `results/diagnostics/extractor_tests.csv`.
- Harder/larger data: n in {2,3,4,5,6,8,10,12}, 100 items per n per condition, 4 few-shot examples per n; all 1,011 v1 pairs excluded.
- Added Pythia family alongside Qwen2.5; active sizes are 0.5B/1.5B/3B Qwen and 160m/410m/1b/1.4b/2.8b. 7B Qwen and 6.9B Pythia do not fit in 8.57 GB fp16.
- Headline metrics are now exactly four: exact match, digit accuracy, gold log-prob per digit, and normalized digit edit distance; terminator log-prob is reported separately.
- v2 outputs are new files with no-overwrite guards; `extraction_check_v2.csv` and `failure_sample_v2.csv` have blank human columns.
- Teammate's hand-labelled v1 CSVs are archived read-only and used as the primary human-label evidence; auto labels are comparison only.
- Alternative template reduced to a small sensitivity run on one model per family and excluded from headline metrics.
- Verified Python runtime is 3.12.13 in this environment (earlier README said 3.13).

Result layout (v2): the five core CSVs (`results/metrics_by_group.csv`,
`results/raw/qwen_answers.csv`, `results/raw/pythia_answers.csv`,
`results/extraction_check_v2.csv`, `results/failure_sample_v2.csv`) plus
`results/summary.json` are the main surface. Supporting figures are in
`results/figures/`; checks/controls/breakdowns are in `results/diagnostics/`;
`results/archive/rocm-pilot-v1/` is read-only.

### 9. Limits

- Three Qwen scale points and five Pythia points; curve fits with fewer than five points are marked non-interpretable.
- 100 items per cell, but only one prompt family comparison and one small alternative-template sensitivity run.
- 7B Qwen and 6.9B Pythia were not run because fp16 weights do not fit in 8.57 GB; 4-bit was unavailable.
- Gold log-prob is teacher-forced on the gold answer, not the probability of generated text.
- v2 human columns are intentionally blank; the primary human-label evidence comes from the archived v1 samples.
- The v1 40-row extraction sample is stratified toward odd outputs, so its agreement is not an overall extractor accuracy estimate.
- Automated failure categories are heuristics; where they conflict with human labels, the human label is primary.

### 10. Verdict

**Pipeline:** pass (with documented fp16 identity near-ties). Automated checks, resume/guarded writes, and four-metric exports are complete; the two fp16 identity near-ties are documented and fp32/batch controls pass; v2 human-label columns remain intentionally blank.

**Design:** inconclusive: three Qwen and five Pythia points, no pre-registered threshold reached; no emergent-transition claim. This is not support for H1. The primary human-label evidence is the archived v1 sample, and the v2 samples await a person.

### Human tasks (v2)

1. Hand-label `results/extraction_check_v2.csv` (correct integer or `NONE`). It is intentionally blank.
2. Hand-label `results/failure_sample_v2.csv` (`carry`, `length`, `formatting`, `other`). It is intentionally blank.
3. Sign off each row in the AI log above and write the AI-use statement and contributions.
4. Read the original papers and check the literature claims, starting with Schaeffer's "92%" and Hu's actual claim.

## v1 (archived)

The following is the original `rocm-pilot-v1` narrative retained for provenance. Its paths
refer to the read-only archive under `results/archive/rocm-pilot-v1/`; the hand-labelled
CSVs there are the human-label source used above.

### 1. Question and hypotheses

**Question.** Does exact-match grading make smooth progress on multi-digit addition look
like a sudden jump as Qwen2.5 base models grow? Compare exact match, digit accuracy, and
gold-answer log-probability, zero-shot versus four-shot.

- **H1 (grading artifact).** Exact match shows a sharper transition across model scale
  than digit accuracy and gold-answer log-probability, because exact match is all-or-
  nothing.
- **H2 (prompt robustness).** The exact-vs-continuous gap is not specific to zero-shot
  prompting; it persists under four-shot prompting.

**Refutation criteria.** H1 is refuted if a continuous metric shows a step of comparable
sharpness at the same scale, or if exact match is as smooth as the continuous metrics.
H2 is refuted if four-shot prompting removes the gap. A genuine step in a continuous
metric is an informative result, not a failed experiment: it would change the framing,
consistent with reports of genuine emergence.

### 2. How to run

From the repository root:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
```

Optional: copy `.env.example` to `.env` and paste a Hugging Face token after
`HF_TOKEN=`. The notebooks read `.env` without printing the token. The Qwen2.5 models
used here are public, so downloads also work without a token. In the executed run the
supplied token was rejected by the Hub, so model downloads ran unauthenticated.

On a CPU-only machine, install the PyTorch CPU wheel explicitly:

```bash
uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

The executed run used the ROCm environment recorded in
`results/archive/rocm-pilot-v1/run_manifest.json`: Python 3.12.13, `torch 2.14.1+rocm7.2`,
`transformers 5.27.1`, device `AMD Radeon Graphics`, dtype `float16`,
`accelerate=True`, and `bitsandbytes=False`. bf16 is advertised by this iGPU but aborts
in the LLVM backend, so the run uses fp16.

Then run the notebooks in order:

```bash
jupyter nbconvert --to notebook --execute --inplace 01_data.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_run.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_analysis.ipynb
```

Notebook 02 uses three small models by default and `RUN_ITEMS_PER_N = 10` for this
pilot. Set it to 100 and add `qwen2.5-7b` and `qwen2.5-14b` to `ACTIVE_MODELS` for the
planned five-model pilot. `choose_quant` selects 4-bit only when `bitsandbytes` and
`accelerate` are available; on this host it returned `"none"` and all models ran in
fp16.

### 3. Pilot results

**These are the executed `rocm-pilot-v1` numbers, not the planned five-model pilot.**
The tables and figures are generated from `results/archive/rocm-pilot-v1/metrics_by_group.csv` and the other
files in `results/`.

The raw files contain 320 rows: 240 main rows (3 models x 4 digit lengths x 2 conditions
x 10 items) plus 80 alternative-template rows for 0.5B and 3B. The tables below use the
240 main rows only. The earlier partial CPU rows are archived under
`results/archive/cpu-pilot-v1/` and are not read by the analysis. Each cell is a mean
over 10 items; 95% bootstrap confidence intervals are in
`results/archive/rocm-pilot-v1/metrics_by_group.csv`.

#### Zero-shot

| n | Model | Exact match | Digit accuracy | Gold log-prob / token |
|---:|---|---:|---:|---:|
| 2 | qwen2.5-0.5b | 0.800 | 0.800 | -0.560 |
| 2 | qwen2.5-1.5b | 0.900 | 0.900 | -0.259 |
| 2 | qwen2.5-3b | 1.000 | 1.000 | -0.204 |
| 3 | qwen2.5-0.5b | 0.700 | 0.750 | -0.506 |
| 3 | qwen2.5-1.5b | 0.800 | 0.875 | -0.180 |
| 3 | qwen2.5-3b | 0.900 | 0.975 | -0.249 |
| 4 | qwen2.5-0.5b | 0.900 | 0.900 | -0.455 |
| 4 | qwen2.5-1.5b | 0.600 | 0.625 | -0.230 |
| 4 | qwen2.5-3b | 1.000 | 1.000 | -0.127 |
| 5 | qwen2.5-0.5b | 0.500 | 0.880 | -0.507 |
| 5 | qwen2.5-1.5b | 0.500 | 0.520 | -0.198 |
| 5 | qwen2.5-3b | 0.800 | 0.940 | -0.172 |

#### Four-shot

| n | Model | Exact match | Digit accuracy | Gold log-prob / token |
|---:|---|---:|---:|---:|
| 2 | qwen2.5-0.5b | 0.800 | 0.883 | -0.110 |
| 2 | qwen2.5-1.5b | 1.000 | 1.000 | -0.012 |
| 2 | qwen2.5-3b | 1.000 | 1.000 | -0.036 |
| 3 | qwen2.5-0.5b | 0.800 | 0.917 | -0.065 |
| 3 | qwen2.5-1.5b | 1.000 | 1.000 | -0.008 |
| 3 | qwen2.5-3b | 1.000 | 1.000 | -0.041 |
| 4 | qwen2.5-0.5b | 0.900 | 0.975 | -0.046 |
| 4 | qwen2.5-1.5b | 0.900 | 0.980 | -0.030 |
| 4 | qwen2.5-3b | 1.000 | 1.000 | -0.013 |
| 5 | qwen2.5-0.5b | 0.700 | 0.920 | -0.119 |
| 5 | qwen2.5-1.5b | 0.900 | 0.940 | -0.034 |
| 5 | qwen2.5-3b | 1.000 | 1.000 | -0.021 |

#### Failure decomposition

Of the 36 exact-match failures in the 240 main rows, 16 are not wrong arithmetic: the
model restated the first operand and stopped at the generation cap (`max_new_tokens =
n + 3`), producing outputs such as `" 10548 + "` instead of an answer. All 16 occur in
zero-shot prompting; four-shot has none. The remaining 20 failures are numeric answers
that differ from the gold value.

| Model | Zero-shot exact | Zero-shot echoes | Zero-shot numeric wrong | Four-shot exact | Four-shot numeric wrong |
|---|---:|---:|---:|---:|---:|
| 0.5B | 29/40 | 6 | 5 | 32/40 | 8 |
| 1.5B | 28/40 | 10 | 2 | 38/40 | 2 |
| 3B | 37/40 | 0 | 3 | 40/40 | 0 |
| **Total** | **94/120** | **16** | **10** | **110/120** | **10** |

This changes the reading of the zero-shot curve. The 1.5B n=4 zero-shot drop to 0.600 is
four truncated echoes, with no numeric wrong answers at that cell. The 0.5B zero-shot
n=2 to 4 failures are also all echoes; its n=5 failures are numeric near-misses. The
four-shot failures are all numeric wrong answers. Overall, 224 of 240 main rows produced
a numeric answer within the generation budget.

#### Alternative template

The alternative template is the bare equation `a + b =`, run zero-shot on 0.5B and 3B.
Its exact match by digit length is:

| Model | n=2 | n=3 | n=4 | n=5 |
|---|---:|---:|---:|---:|
| 0.5B | 6/10 | 7/10 | 9/10 | 4/10 |
| 3B | 10/10 | 8/10 | 8/10 | 7/10 |

Compared with the main zero-shot prompt (0.5B: 8/7/9/5; 3B: 10/9/10/8), item-level
outcomes differ on 13/40 items for 0.5B and 4/40 for 3B. Prompt format therefore matters,
especially for 3B at n=3--5. These 80 rows are summarized here but are not included in
the main tables.

#### What the numbers show

- There is no monotonic scale transition in zero-shot exact match. The sequences are
  0.800/0.900/1.000 at n=2, 0.700/0.800/0.900 at n=3, 0.900/0.600/1.000 at n=4, and
  0.500/0.500/0.800 at n=5. The n=4 sequence is not monotonic.
- The zero-shot curve is partly a format-compliance curve, not a pure arithmetic curve.
  All 16 echoes are zero-shot and all 20 non-echo failures are numeric wrong answers.
  In the cells with echoes, exact match measures whether the model answered within
  `max_new_tokens = n + 3`, not only whether it computed correctly. Four-shot removes
  the echoes, so it is the cleaner scale comparison.
- Exact match is not sharper than digit accuracy here. At n=5 the two metrics are
  0.500 vs 0.880 (0.5B), 0.500 vs 0.520 (1.5B), and 0.800 vs 0.940 (3B). The strict
  metric is lower, as expected for an all-or-nothing rule, but it does not create a
  scale threshold.
- Gold log-probability improves in some cells but is not a clean scale function. For
  example, zero-shot n=3 runs -0.506/-0.180/-0.249 across 0.5B/1.5B/3B, while n=2 runs
  -0.560/-0.259/-0.204.
- Four-shot prompting raises or ties exact match in all 12 model x n cells and raises it
  strictly in 8. At n=5, exact match is 0.700/0.900/1.000 and log-probability is
  -0.119/-0.034/-0.021, versus 0.500/0.500/0.800 and -0.507/-0.198/-0.172 zero-shot.
  This is a general performance increase, not a new scale jump.
- Every cell has 10 items, so the intervals are wide. These tables are descriptive, not
  significance tests for an emergence point.

![Zero-shot metrics vs model size](results/archive/rocm-pilot-v1/fig1_metrics_vs_size.png)

![Zero-shot vs four-shot](results/archive/rocm-pilot-v1/fig2_zero_vs_few.png)

The 80 alternative-template rows are written to `results/archive/rocm-pilot-v1/raw/` but are not included in
these main tables.

### 4. Verification

A check counts only if it compares against an independent reference. The table reports
what each check could not detect.

| Check | Result | Limit |
|---|---|---|
| Data generator (`01_data.ipynb`) | pass: 400 pilot, 600 full, 16 few-shot items | Column-wise string addition and duplicate/disjointness checks cannot detect a shared misconception about what an n-digit addition item should sample |
| Tokenization round-trip | 320/320 rows pass, 0 failed | Uses the same tokenizer as scoring |
| Teacher-forced identity | 204 qualifying rows, 0 failures out of 320 | Only rows whose raw text is exactly space + gold; final newline excluded; consistency check, not an independent scorer |
| Scorer vs `model.generate(..., output_scores=True)` | 30 rows, max abs diff 0.023159, argmax agreement true | Same weights and tokenizer; different code path, not an independent model |
| fp32 scorer control, 0.5B | 5 rows, max abs diff 1.594e-05 | 0.5B only; checks numerical noise, not a second model |
| Batch size 1 vs batched, 3B | 20 rows, same-raw rate 1.000, exact agreement 1.000 | 3B only, small fixed sample |
| fp16 vs 4-bit control, 3B | skipped: bitsandbytes unavailable | The 4-bit path was not executed on this host |
| Human extraction agreement | pending: 0 of 40 rows labelled | The agent did not fill `human_label` |
| Curve fit and power simulation | synthetic validation only | The real fit has 3 points and is descriptive, not a powered test |

All 16 real curve fits over 3 model points are marked `interpretable=False`; a
two-parameter sigmoid can fit three points almost exactly. At the observed point-level
noise of 0.0235, the five-point synthetic recovery rate is 0.902 for a true linear curve
and 1.000 for a true sigmoid. At noise 0.050 the linear recovery rate falls to 0.628
while sigmoid recovery is 0.980. That is a property of the simulation, not evidence
about the observed three-point curves.

The automatic failure sample contains 36 exact-match failures out of 240 main rows. Over
all 36, the auto heuristic labels 11 `carry`, 8 `length`, and 17 `other`
(`results/archive/rocm-pilot-v1/failure_counts_all.csv`). The 30-row stratified sample written to
`results/archive/rocm-pilot-v1/failure_sample.csv` gives 10 `carry`, 8 `length`, and 12 `other`
(`results/archive/rocm-pilot-v1/failure_counts.csv`); because the sample is stratified, those proportions are
not estimates of the full-failure proportions. These are heuristics; the
`human_category` column is blank and no human failure counts are available.

### 5. AI log

Consequential AI-written pieces are listed here. The "human sign-off" column is for the
students and is intentionally blank.

| AI output | Independent check | Error found | Correction and recheck | Human sign-off |
|---|---|---|---|---|
| Data generator (`01_data.ipynb`) | Column-wise string addition vs Python `a + b`; duplicate and few-shot disjointness asserts; exact digit-length asserts | None found; the check cannot detect a shared misconception about what "n-digit addition" should sample | No correction needed; rerun passed on 400 pilot + 600 full + 16 few-shot items | |
| Scorer (`02_run.ipynb`) | Teacher-forced log-probs vs `model.generate(..., output_scores=True)`; tokenization round-trip; argmax identity check | No alignment error found. fp16 showed log-prob differences up to 0.023159 between generation and a full teacher-forced forward; fp32 0.5B control showed 1.594e-05, so this is numerical, not misalignment | Added the fp32 numeric control and changed the check to require argmax agreement, not a tiny low-precision log-prob difference | |
| Run/check aggregation (`02_run.ipynb`, `03_analysis.ipynb`) | Per-model row counts against `run_manifest.json`: 120 / 80 / 120 | The deduplication key omitted the model name, so the checks collapsed 320 rows to the first 120 (0.5B only); the 3B batch control was not run | Added `model` to the key and re-ran the checks; analyses now use all 320 rows and the 3B batch control has 20 rows | |
| Extractor (`02_run.ipynb`) | 40-row human-labelled CSV; agreement and disagreements reported by `03_analysis.ipynb` | Pending human labels | The extractor is intentionally the simple "first integer" rule; known failure mode is comma-formatted or multi-number output | |
| Curve fit (`03_analysis.ipynb`) | Synthetic recovery test with known linear and known sigmoid curves; power simulation at observed noise | None found in the synthetic check; with three scale points the real fits are degenerate, so the check cannot establish a shape | Real curve comparison is marked descriptive; a five-point GPU run is required for the planned AIC comparison | |

### 6. Limits

- Only three scale points in the executed pilot. A two-parameter sigmoid can fit three
  points nearly exactly, so the real curve comparison is descriptive, not a powered test.
- Each table cell has 10 items, not 100. The bootstrap intervals are correspondingly
  wide.
- One model family (Qwen2.5) and base models only. Qwen's math-heavy pretraining may
  shift the failure region.
- 7B and 14B were not run. The 4-bit 14B path was not executed because `bitsandbytes`
  was unavailable, and the fp16-vs-4-bit control was skipped for the same reason.
- Exact match is string equality after extraction. It is not the same as requiring every
  gold token to be the argmax, although the identity check covers the strict subset.
- Generation is capped at `max_new_tokens = n + 3`. That is enough for a direct answer but
  not for a model that restates the problem first. In 16 zero-shot rows the model emitted
  `" <first operand> + "` and stopped at the cap; these are counted as exact-match
  failures but are format failures, not arithmetic errors. Four-shot has no such rows,
  so the zero-shot curve is partly a prompt-format artefact.
- Gold log-probability is teacher-forced, not the probability of the generated text. It
  is a counterfactual score for the gold answer.
- The extractor takes the first integer. Comma-formatted numbers and multi-number
  generations are known failure modes; the human sample is designed to expose them.
- Few-shot examples are fixed and disjoint from the evaluation pairs, but they may still
  appear in pretraining data. Random pairs reduce exact memorisation, not procedural
  contamination.
- Prompt sensitivity is tested only by one alternative template on 0.5B and 3B, and
  those 80 rows are not part of the main tables.
- The executed GPU run uses fp16 and greedy decoding. The batch control is 3B-only.
- Human extraction labels and failure labels are pending. Without them the go/no-go
  check is incomplete.
- The 40-row extraction sample is not random: it puts odd rows first and includes the 16
  no-answer echoes. If those echoes are labelled `NONE`, the best possible extraction
  agreement is 24/40 = 0.60, and the sample cannot estimate overall extraction accuracy.

### 7. Go / no-go

**Provisional verdict: no-go for an emergence claim from this pilot; go only for a
better-powered replication after the human checks are complete.**

The three-model pilot shows high, non-monotonic exact match and digit accuracy with no
sharp scale transition. Exact match is sometimes much lower than digit accuracy (n=5,
0.5B: 0.500 vs 0.880), which is the expected all-or-nothing strictness, not evidence
that exact grading manufactures a scale jump. The zero-shot non-monotonicity is also
partly a format effect: 16 zero-shot rows are truncated prompt echoes, while four-shot
has none. Four-shot exact match rises more smoothly with scale (0.800/1.000/1.000 at
n=2, 0.800/1.000/1.000 at n=3, 0.900/0.900/1.000 at n=4, 0.700/0.900/1.000 at n=5) and
is the cleaner comparison. Gold log-probability improves in some cells but does not form
a threshold either. H1 is therefore not supported by this run. Four-shot prompting
generally raises performance but does not introduce a scale threshold, so H2 is not
supported as stated.

The automated `failure_region_exists` flag is true, but that flag only asks whether
exact match spans below 0.95 and above 0.05 somewhere in the run. It does not distinguish
a step from a smooth or noisy change.

The formal go/no-go remains incomplete because 0 of 40 extraction rows are human
labelled. Before spending compute on the planned five-model study: fill
`results/archive/rocm-pilot-v1/extraction_check.csv`, re-run `03_analysis.ipynb`, and judge whether the
extraction agreement is high enough to trust the automatic extractor. If the three-model
curves remain flat, either narrow the emergence claim or increase both the item count
and the model range; do not report a five-model emergence result from this pilot.

### Human tasks

The agent cannot do these:

1. Hand-label `results/archive/rocm-pilot-v1/extraction_check.csv` (write the correct integer, or `NONE`).
2. Hand-label `results/archive/rocm-pilot-v1/failure_sample.csv` (`carry`, `length`, `formatting`, `other`).
3. Read the original papers and check the literature claims, starting with Schaeffer's
   "92%" and Hu's actual claim.
4. Sign off each AI-log row and write the AI-use statement and contributions.

