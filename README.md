# Emergent abilities pilot: multi-digit addition

A small pilot asking whether exact-match grading turns smooth progress in multi-digit
addition into a sudden jump as Qwen2.5 base models grow, and whether continuous metrics
tell a different story.

**Status:** Executed ROCm GPU pilot on three small Qwen2.5 base models (0.5B, 1.5B, 3B),
10 items per digit length and condition. The 7B and 14B models were **not downloaded or
run**. The zero-shot exact-match curve is partly confounded by truncated prompt echoes;
the four-shot curve is the cleaner scale comparison. Human extraction and failure labels
are **pending**. The go/no-go verdict is therefore provisional.

## 1. Question and hypotheses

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

## 2. How to run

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
`results/run_manifest.json`: Python 3.12.13, `torch 2.14.1+rocm7.2`,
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

## 3. Pilot results

**These are the executed `rocm-pilot-v1` numbers, not the planned five-model pilot.**
The tables and figures are generated from `results/metrics_by_group.csv` and the other
files in `results/`.

The raw files contain 320 rows: 240 main rows (3 models x 4 digit lengths x 2 conditions
x 10 items) plus 80 alternative-template rows for 0.5B and 3B. The tables below use the
240 main rows only. The earlier partial CPU rows are archived under
`results/archive/cpu-pilot-v1/` and are not read by the analysis. Each cell is a mean
over 10 items; 95% bootstrap confidence intervals are in
`results/metrics_by_group.csv`.

### Zero-shot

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

### Four-shot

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

### Failure decomposition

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

### Alternative template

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

### What the numbers show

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

![Zero-shot metrics vs model size](results/fig1_metrics_vs_size.png)

![Zero-shot vs four-shot](results/fig2_zero_vs_few.png)

The 80 alternative-template rows are written to `results/raw/` but are not included in
these main tables.

## 4. Verification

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
(`results/failure_counts_all.csv`). The 30-row stratified sample written to
`results/failure_sample.csv` gives 10 `carry`, 8 `length`, and 12 `other`
(`results/failure_counts.csv`); because the sample is stratified, those proportions are
not estimates of the full-failure proportions. These are heuristics; the
`human_category` column is blank and no human failure counts are available.

## 5. AI log

Consequential AI-written pieces are listed here. The "human sign-off" column is for the
students and is intentionally blank.

| AI output | Independent check | Error found | Correction and recheck | Human sign-off |
|---|---|---|---|---|
| Data generator (`01_data.ipynb`) | Column-wise string addition vs Python `a + b`; duplicate and few-shot disjointness asserts; exact digit-length asserts | None found; the check cannot detect a shared misconception about what "n-digit addition" should sample | No correction needed; rerun passed on 400 pilot + 600 full + 16 few-shot items | |
| Scorer (`02_run.ipynb`) | Teacher-forced log-probs vs `model.generate(..., output_scores=True)`; tokenization round-trip; argmax identity check | No alignment error found. fp16 showed log-prob differences up to 0.023159 between generation and a full teacher-forced forward; fp32 0.5B control showed 1.594e-05, so this is numerical, not misalignment | Added the fp32 numeric control and changed the check to require argmax agreement, not a tiny low-precision log-prob difference | |
| Run/check aggregation (`02_run.ipynb`, `03_analysis.ipynb`) | Per-model row counts against `run_manifest.json`: 120 / 80 / 120 | The deduplication key omitted the model name, so the checks collapsed 320 rows to the first 120 (0.5B only); the 3B batch control was not run | Added `model` to the key and re-ran the checks; analyses now use all 320 rows and the 3B batch control has 20 rows | |
| Extractor (`02_run.ipynb`) | 40-row human-labelled CSV; agreement and disagreements reported by `03_analysis.ipynb` | Pending human labels | The extractor is intentionally the simple "first integer" rule; known failure mode is comma-formatted or multi-number output | |
| Curve fit (`03_analysis.ipynb`) | Synthetic recovery test with known linear and known sigmoid curves; power simulation at observed noise | None found in the synthetic check; with three scale points the real fits are degenerate, so the check cannot establish a shape | Real curve comparison is marked descriptive; a five-point GPU run is required for the planned AIC comparison | |

## 6. Limits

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

## 7. Go / no-go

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
`results/extraction_check.csv`, re-run `03_analysis.ipynb`, and judge whether the
extraction agreement is high enough to trust the automatic extractor. If the three-model
curves remain flat, either narrow the emergence claim or increase both the item count
and the model range; do not report a five-model emergence result from this pilot.

## Human tasks

The agent cannot do these:

1. Hand-label `results/extraction_check.csv` (write the correct integer, or `NONE`).
2. Hand-label `results/failure_sample.csv` (`carry`, `length`, `formatting`, `other`).
3. Read the original papers and check the literature claims, starting with Schaeffer's
   "92%" and Hu's actual claim.
4. Sign off each AI-log row and write the AI-use statement and contributions.
