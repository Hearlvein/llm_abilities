from pathlib import Path
import pandas as pd

AUDIT_PATH = Path("manual_audit.csv")
HUMAN_COLS = [
    "human_extracted_pred",
    "human_answer_type",
    "human_exact_match",
    "agrees_with_code",
    "notes",
]


def is_labeled(df: pd.DataFrame) -> bool:
    """Return True if all rows have human_answer_type and human_exact_match filled."""
    if df.empty or not all(col in df.columns for col in HUMAN_COLS):
        return False
    required = ["human_answer_type", "human_exact_match"]
    return all(df[col].astype(str).str.strip().ne("").all() for col in required)


def normalize_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().map(
        {"true": "True", "1": "True", "yes": "True", "false": "False", "0": "False", "no": "False"}
    )


def print_analysis(df: pd.DataFrame) -> None:
    df = df.fillna("").copy()
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()

    pred_ok = df["prediction_normalized"] == df["human_extracted_pred"]
    type_ok = df["answer_type"] == df["human_answer_type"]
    em_ok = normalize_bool(df["exact_match"]) == normalize_bool(df["human_exact_match"])
    all_ok = pred_ok & type_ok & em_ok

    print(f"Loaded {len(df)} audited rows (human labels preserved).\n")
    print("=== Agreement Summary ===")
    print(f"Extracted prediction agreement: {pred_ok.sum()}/{len(df)} ({pred_ok.mean():.1%})")
    print(f"Answer type agreement:          {type_ok.sum()}/{len(df)} ({type_ok.mean():.1%})")
    print(f"Exact match agreement:          {em_ok.sum()}/{len(df)} ({em_ok.mean():.1%})")
    print(f"Full row agreement:             {all_ok.sum()}/{len(df)} ({all_ok.mean():.1%})\n")

    print("=== Breakdown by Family x Answer Type ===")
    print(pd.crosstab(df["family"], df["answer_type"], margins=True))
    print("\n=== Breakdown by Family x Condition ===")
    print(pd.crosstab(df["family"], df["condition"], margins=True))


def generate_template() -> pd.DataFrame:
    """Create a fresh stratified audit CSV only when no labeled audit exists."""
    import study

    records = study.load_records()
    scored = pd.DataFrame(study.score_records(records))
    sample = (
        scored.sample(frac=1, random_state=42)
        .groupby(["family", "answer_type"], sort=False)
        .head(4)
        .sort_values(["family", "answer_type"])
        .reset_index(drop=True)
    )
    cols = [
        "family", "model", "condition", "n", "task_id", "a", "b", "gold",
        "response", "prediction_normalized", "answer_type", "exact_match",
    ]
    out = sample[cols].copy()
    for col in HUMAN_COLS:
        out[col] = ""
    out.to_csv(AUDIT_PATH, index=False)
    print(f"Generated blank audit template: {AUDIT_PATH} ({len(out)} rows)")
    return out


if __name__ == "__main__":
    if AUDIT_PATH.exists():
        df_audit = pd.read_csv(AUDIT_PATH, dtype=str).fillna("")
        if is_labeled(df_audit):
            print_analysis(df_audit)
        else:
            print(f"{AUDIT_PATH} exists but is incomplete. Finish filling human labels (columns kept intact).")
    else:
        generate_template()

