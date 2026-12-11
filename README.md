# Emergent abilities pilot: multi-digit addition

A small pilot asking whether exact-match grading turns smooth progress in multi-digit
addition into a sudden jump as Qwen2.5 base models grow, and whether continuous metrics
tell a different story.

**Status:** CPU pilot on three small models (0.5B, 1.5B, 3B), 10 items per digit length
and condition. The full 100-item pilot data and the GPU/4-bit code paths are in the
notebooks, but the 7B and 14B models were **not downloaded or run** on this machine.
Human extraction and failure labels are **pending**. The go/no-go verdict is therefore
provisional.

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
used here are public, so the token is not required for this CPU pilot.

On a CPU-only machine, install the PyTorch CPU wheel explicitly:

```bash
uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

Then run the notebooks in order:

```bash
jupyter nbconvert --to notebook --execute --inplace 01_data.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_run.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_analysis.ipynb
```

Notebook 02 uses three small models by default and `RUN_ITEMS_PER_N = 10` for the CPU
pilot. On a GPU host, set `RUN_ITEMS_PER_N = 100` and add `qwen2.5-7b` and
`qwen2.5-14b` to `ACTIVE_MODELS`; `choose_quant` selects bf16 or 4-bit from available
VRAM. The 14B path uses `bitsandbytes` and is untested on this CPU-only machine.

## 3. Pilot results

**These are the executed CPU-pilot numbers, not the planned 5-model pilot.** The tables
and figures below are generated from the CSV/JSON files in `results/`; the exact-match,
digit-accuracy, and log-probability means come from `results/metrics_by_group.csv`.

<!-- RESULTS_PLACEHOLDER -->

## 4. Verification

A check counts only if it compares against an independent reference. The table reports
what each check could not detect.

<!-- VERIFICATION_PLACEHOLDER -->

## 5. AI log

Consequential AI-written pieces are listed here. The "human sign-off" column is for the
students and is intentionally blank.

| AI output | Independent check | Error found | Correction and recheck | Human sign-off |
|---|---|---|---|---|
| Data generator (`01_data.ipynb`) | Column-wise string addition vs Python `a + b`; duplicate and few-shot disjointness asserts; exact digit-length asserts | None found; the check cannot detect a shared misconception about what "n-digit addition" should sample | No correction needed; rerun passed on 400 pilot + 600 full + 16 few-shot items | |
| Scorer (`02_run.ipynb`) | Teacher-forced log-probs vs `model.generate(..., output_scores=True)`; tokenization round-trip; argmax identity check | No code error found. bf16 CPU showed log-prob differences up to ~0.05 between generation and a full teacher-forced forward; fp32 0.5B control showed ~7e-6, so this is numerical, not misalignment | Added the fp32 numeric control and changed the check to require argmax agreement, not a tiny bf16 log-prob difference | |
| Extractor (`02_run.ipynb`) | 40-row human-labelled CSV; agreement and disagreements reported by `03_analysis.ipynb` | Pending human labels | The extractor is intentionally the plan's simple "first integer" rule; known failure mode is comma-formatted or multi-number output | |
| Curve fit (`03_analysis.ipynb`) | Synthetic recovery test with known linear and known sigmoid curves; power simulation at observed noise | None found in the synthetic check; with three scale points the real fits are degenerate, so the check cannot establish a shape | Real curve comparison is marked descriptive; a five-point GPU run is required for the planned AIC comparison | |

## 6. Limits

- Only three scale points in the executed pilot. A two-parameter sigmoid can fit three
  points nearly exactly, so the real curve comparison is descriptive, not a powered test.
- One model family (Qwen2.5) and base models only. Qwen's math-heavy pretraining may
  shift the failure region.
- 7B and 14B were not run. The 4-bit 14B path and the fp16-vs-4-bit control are
  implemented but skipped without CUDA.
- Exact match is string equality after extraction. It is not the same as requiring every
  gold token to be the argmax, although the identity check covers the strict subset.
- Gold log-probability is teacher-forced, not the probability of the generated text. It
  is a counterfactual score for the gold answer.
- The extractor takes the first integer. Comma-formatted numbers and multi-number
  generations are known failure modes; the human sample is designed to expose them.
- Few-shot examples are fixed and disjoint from the evaluation pairs, but they may still
  appear in pretraining data. Random pairs reduce exact memorisation, not procedural
  contamination.
- Prompt sensitivity is tested only by one alternative template on 0.5B and 3B.
- The CPU pilot uses `bfloat16` and greedy decoding. The batch control is 3B-only.
- Human extraction labels and failure labels are pending. Without them the go/no-go
  check is incomplete.

## 7. Go / no-go

<!-- VERDICT_PLACEHOLDER -->

## Human tasks

The agent cannot do these:

1. Hand-label `results/extraction_check.csv` (write the correct integer, or `NONE`).
2. Hand-label `results/failure_sample.csv` (`carry`, `length`, `formatting`, `other`).
3. Read the original papers and check the literature claims, starting with Schaeffer's
   "92%" and Hu's actual claim.
4. Sign off each AI-log row and write the AI-use statement and contributions.
