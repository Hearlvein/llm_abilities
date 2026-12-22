# Results index

The five core CSVs to open first, plus the summary kept alongside them:

1. `metrics_by_group.csv` — headline grouped metrics (primary read).
2. `raw/qwen_answers.csv` — full flattened Qwen v2 answers (4,800 rows).
3. `raw/pythia_answers.csv` — full flattened Pythia v2 answers (8,000 rows).
4. `extraction_check_v2.csv` — 40-row v2 extraction hand-check (blank `human_label`).
5. `failure_sample_v2.csv` — 30-row v2 failure hand-check (blank `human_category`).
6. `summary.json` — machine-readable verdict and check summary (kept top-level with core outputs).

Supporting material:

- `figures/` — the three headline plots used by the README.
- `diagnostics/` — checks, controls, curve fits, failure/agreement breakdowns, scorer/manifest/runtime tables, and v1-derived summaries. Open these when auditing a specific claim.
- `raw/` — raw JSONL generations and `alt_template_v2.jsonl`.
- `archive/rocm-pilot-v1/` — **read-only** v1 artifacts, including CMisino’s hand-labelled `extraction_check.csv` and `failure_sample.csv`. Do not rewrite or relabel.

Notes:
- v2 human-label columns are intentionally blank; do not auto-fill.
- `results/archive/` and `data/archive/` are preserved as historical records.
