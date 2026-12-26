"""Shared data, prompt, scoring, and model-run utilities for the LLM addition study.

Safe to import without torch/transformers: model runtime packages are imported only
inside the model functions. All paths resolve from an explicit ROOT so the same file
works from a local checkout or an interactive session.
"""

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from metrics import (
    digit_accuracy,
    edit_similarity,
    exact_match,
    gold_logprob_per_digit,
    levenshtein_distance,
    normalize_number,
)

csv.field_size_limit(10**7)


def _find_root():
    env = os.environ.get("LLM_ADDITION_ROOT")
    if env:
        return Path(env).resolve()
    candidates = [Path.cwd(), Path.cwd().parent]
    try:
        candidates.append(Path(__file__).resolve().parent)
    except NameError:
        pass
    for candidate in candidates:
        if (candidate / "study.json").exists():
            return candidate.resolve()
    return Path.cwd().resolve()


ROOT = _find_root()
STUDY = json.loads((ROOT / "study.json").read_text(encoding="utf-8"))
MODEL_REGISTRY = STUDY["models"]
CONDITION_MAP = STUDY["prompt_conditions"]
METRIC_NAMES = ("exact_match", "digit_accuracy", "edit_similarity", "gold_logprob_per_digit")
ANSWER_TYPES = ("correct", "copied_operand", "wrong_number", "no_number")
BOOTSTRAP_SEED = 20261222
BOOTSTRAP_RESAMPLES = 2000

INTEGER_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d[\d,]*(?![A-Za-z0-9_])")
ANSWER_MARKER_RE = re.compile(r"(?i)(?:\bfinal\s+)?\banswer\s*(?:is|:|=)|\bA\s*:")
LEADING_ANSWER_RE = re.compile(r"^\s*([-+]?\d[\d,]*)\b(?!\s*[+*/=-])")
EQUATION_LINE_RE = re.compile(r"(?m)^\d+ \+ \d+ = \d+$")

ANSWER_CSV_COLUMNS = (
    "model", "family", "checkpoint", "params_b", "task_id", "condition",
    "n", "a", "b", "gold", "prompt_variant", "prompt", "raw", "decoding",
    "max_new_tokens", "dtype", "gold_logprob_sum", "quant",
)
TOKEN_CSV_COLUMNS = (
    "model", "task_id", "condition", "token_index", "token", "logprob",
)


def load_study():
    return STUDY


def model_family(model):
    return MODEL_REGISTRY[model]["family"]


def family_dir(family):
    path = ROOT / "data" / ("qwen" if family == "qwen2.5" else family)
    return path


def answer_csv_path(model):
    return family_dir(model_family(model)) / f"{model}-answers.csv"


def token_csv_path(model):
    return family_dir(model_family(model)) / f"{model}-gold-tokens.csv"


def data_files():
    files = []
    for family in ("pythia", "qwen2.5"):
        directory = family_dir(family)
        if directory.exists():
            files.extend(sorted(directory.glob("*-answers.csv")))
    return files


def _csv_text(value):
    return "" if value is None else str(value)


def _optional_float(value):
    if value is None:
        return None
    text = str(value).strip()
    return None if text == "" else float(text)


def count_carries(a, b):
    carry = 0
    total = 0
    for ca, cb in zip(reversed(str(int(a))), reversed(str(int(b)))):
        column = int(ca) + int(cb) + carry
        if column >= 10:
            total += 1
        carry = column // 10
    return total


def prompt_variant(prompt):
    if not prompt:
        return "unknown"
    text = prompt.strip()
    if text.startswith("Q: What is "):
        return "main"
    if re.fullmatch(r"\d+ \+ \d+ =", text) or EQUATION_LINE_RE.search(text):
        return "equation"
    return "other"


def load_prompt_templates():
    zero = (ROOT / "prompts" / "zero_shot.txt").read_text(encoding="utf-8").strip()
    sections = {}
    current = None
    for line in (ROOT / "prompts" / "four_shot.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("[n="):
            current = int(line[3:-1])
            sections[current] = []
        elif current is not None and line and not line.startswith("#"):
            sections[current].append(line)
    four = {n: "\n".join(lines) for n, lines in sections.items()}
    return {"zero_shot": zero, "four_shot": four}


def canonical_condition(condition):
    return CONDITION_MAP.get(condition, condition)


def build_prompt(condition, a, b, n=None):
    """Build an exact main-format prompt from the two files in prompts/."""
    condition = canonical_condition(condition)
    templates = load_prompt_templates()
    if condition == "zero_shot":
        return templates["zero_shot"].format(a=a, b=b)
    if condition == "four_shot":
        return templates["four_shot"][int(n)].format(a=a, b=b)
    raise ValueError(f"unknown prompt condition: {condition}")


def canonical_questions(records=None):
    """Derive the unique question table from the active CSV data."""
    questions = {}
    for row in (records or load_records()):
        task_id = row["task_id"]
        item = {
            "task_id": task_id,
            "n": int(row["n"]),
            "a": int(row["a"]),
            "b": int(row["b"]),
            "gold": normalize_number(row["gold"]),
        }
        if task_id in questions and questions[task_id] != item:
            raise ValueError(f"conflicting question/gold for task_id {task_id}")
        questions[task_id] = item
    return [questions[key] for key in sorted(questions, key=lambda k: (questions[k]["n"], k))]


def normalize_record(record):
    model = record["model"]
    spec = MODEL_REGISTRY.get(model, {})
    gold = normalize_number(record["gold"])
    condition = canonical_condition(record["condition"])
    prompt = record.get("prompt")
    response = record.get("raw")
    if response == "":
        # csv.DictReader turns an empty field into ''; preserve the empty-string answer.
        response = ""
    answer_token_strings = record.get("answer_token_strings")
    answer_token_logprobs = record.get("answer_token_logprobs")
    answer_text = record.get("answer_text")
    if answer_text is None and answer_token_strings:
        answer_text = "".join(answer_token_strings)
    gold_logprob_sum = _optional_float(record.get("gold_logprob_sum"))
    if answer_token_logprobs is not None and not isinstance(answer_token_logprobs, list):
        answer_token_logprobs = list(answer_token_logprobs)
    return {
        "model": model,
        "family": spec.get("family", record.get("family")),
        "checkpoint": spec.get("checkpoint", record.get("model_id", record.get("checkpoint"))),
        "params_b": spec["parameters"] / 1e9 if spec else None,
        "task_id": record["task_id"],
        "condition": condition,
        "prompt_variant": record.get("prompt_variant") or prompt_variant(prompt),
        "n": int(record["n"]),
        "a": int(record["a"]),
        "b": int(record["b"]),
        "gold": gold,
        "n_carries": count_carries(record["a"], record["b"]),
        "prompt": prompt,
        "response": response,
        "answer_token_strings": answer_token_strings,
        "answer_token_logprobs": answer_token_logprobs,
        "answer_text": answer_text,
        "gold_logprob_sum": gold_logprob_sum,
        "gold_logprob_per_digit": gold_logprob_per_digit(
            {
                "gold": gold,
                "answer_token_strings": answer_token_strings,
                "answer_token_logprobs": answer_token_logprobs,
                "answer_text": answer_text,
                "gold_logprob_sum": gold_logprob_sum,
            },
            gold,
        ),
    }


def load_csv_run(run_dir):
    """Load a family folder or any directory containing `<model>-answers.csv` files."""
    run_dir = Path(run_dir)
    answer_files = sorted(run_dir.glob("*-answers.csv"))
    if not answer_files:
        raise FileNotFoundError(f"no *-answers.csv files in {run_dir}")
    records = []
    for answer_file in answer_files:
        model = answer_file.name[: -len("-answers.csv")]
        token_file = run_dir / f"{model}-gold-tokens.csv"
        tokens_by_key = {}
        if token_file.exists():
            with open(token_file, encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    key = (row["task_id"], canonical_condition(row["condition"]))
                    tokens_by_key.setdefault(key, []).append(
                        (int(row["token_index"]), row["token"], float(row["logprob"]))
                    )
        with open(answer_file, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                key = (row["task_id"], canonical_condition(row["condition"]))
                token_rows = sorted(tokens_by_key.get(key, []), key=lambda t: t[0])
                raw = dict(row)
                raw["raw"] = row.get("raw", "")
                raw["answer_token_strings"] = [t[1] for t in token_rows] or None
                raw["answer_token_logprobs"] = [t[2] for t in token_rows] or None
                raw["answer_text"] = "".join(t[1] for t in token_rows) if token_rows else None
                raw["gold_logprob_sum"] = _optional_float(row.get("gold_logprob_sum"))
                records.append(normalize_record(raw))
    keys = [(r["model"], r["condition"], r["task_id"]) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate (model, condition, task_id) keys in {run_dir}")
    return records


def load_records(paths=None):
    """Load all active CSV records from data/qwen and data/pythia."""
    if paths is not None:
        if isinstance(paths, (str, Path)):
            p = Path(paths)
            if p.is_dir():
                return load_csv_run(p)
            if p.name.endswith("-answers.csv"):
                return load_csv_run(p.parent)
            raise ValueError(f"unsupported record path: {p}")
        records = []
        seen = set()
        for p in paths:
            p = Path(p)
            if p.is_dir():
                part = load_csv_run(p)
            elif p.name.endswith("-answers.csv"):
                part = load_csv_run(p.parent)
            else:
                raise ValueError(f"unsupported record path: {p}")
            for r in part:
                key = (r["model"], r["condition"], r["task_id"])
                if key in seen:
                    continue
                seen.add(key)
                records.append(r)
        return records

    records = []
    for family in ("pythia", "qwen2.5"):
        directory = family_dir(family)
        if directory.exists() and list(directory.glob("*-answers.csv")):
            records.extend(load_csv_run(directory))
    if not records:
        raise FileNotFoundError("no CSV data found under data/qwen or data/pythia")
    return records


def bounded_response(response):
    if response is None:
        return ""
    cuts = [response.find(marker) for marker in ("\n", r"\n")]
    cuts = [cut for cut in cuts if cut != -1]
    return response[: min(cuts)] if cuts else str(response)


def extract_prediction(response):
    """Extract one numeric answer from a response up to its first line or literal `\\n` boundary."""
    text = bounded_response(response)
    markers = list(ANSWER_MARKER_RE.finditer(text))
    if markers:
        found = INTEGER_RE.findall(text[markers[-1].end() :])
        return found[0] if found else None
    if "=" in text:
        found = INTEGER_RE.findall(text.rsplit("=", 1)[1])
        return found[0] if found else None
    lead = LEADING_ANSWER_RE.match(text)
    if lead:
        return lead.group(1)
    if "+" in text:
        return None
    found = INTEGER_RE.findall(text)
    return found[-1] if found else None




def classify_answer(prediction, gold, a, b):
    pred = normalize_number(prediction)
    if pred is None:
        return "no_number"
    if pred == normalize_number(gold):
        return "correct"
    if pred in {normalize_number(a), normalize_number(b)}:
        return "copied_operand"
    return "wrong_number"


def item_scores(record):
    prediction = extract_prediction(record["response"])
    gold = record["gold"]
    return {
        "prediction": prediction,
        "prediction_normalized": normalize_number(prediction),
        "exact_match": exact_match(prediction, gold),
        "digit_accuracy": digit_accuracy(prediction, gold),
        "edit_similarity": edit_similarity(prediction, gold),
        "gold_logprob_per_digit": record["gold_logprob_per_digit"],
        "answer_type": classify_answer(prediction, gold, record["a"], record["b"]),
    }


def score_records(records):
    """Return records with parsed prediction and all four metric scores attached."""
    return [{**record, **item_scores(record)} for record in records]


def coverage_table(records, questions=None):
    """Check main/condition coverage for each model against the canonical question set."""
    questions = questions or canonical_questions(records)
    expected = {q["task_id"] for q in questions}
    rows = []
    for model in sorted({r["model"] for r in records}):
        part = [r for r in records if r["model"] == model]
        for condition in ("zero_shot", "four_shot"):
            group = [r for r in part if r["condition"] == condition]
            main = [r for r in group if r["prompt_variant"] == "main"]
            task_ids = {r["task_id"] for r in main}
            rows.append({
                "model": model,
                "family": part[0]["family"],
                "condition": condition,
                "records": len(group),
                "main_records": len(main),
                "unique_main_tasks": len(task_ids),
                "missing_tasks": len(expected - task_ids),
                "extra_tasks": len(task_ids - expected),
                "other_variant_records": len(group) - len(main),
                "complete_main": task_ids == expected and len(main) == len(expected),
            })
    return rows


def complete_main_models(records):
    rows = coverage_table(records)
    by_model = {}
    for row in rows:
        by_model.setdefault(row["model"], []).append(row["complete_main"])
    return sorted(model for model, flags in by_model.items() if all(flags))


def group_seed(*parts):
    key = "|".join([str(BOOTSTRAP_SEED), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


def bootstrap_ci(values, seed, n_boot=BOOTSTRAP_RESAMPLES):
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if len(arr) == 0:
        return (None, None)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def summarize_group(rows, metric, seed_parts):
    values = [row[metric] for row in rows if row.get(metric) is not None]
    lo, hi = bootstrap_ci(values, group_seed(*seed_parts))
    return {
        "mean": float(np.mean(values)) if values else None,
        "ci_lo": lo,
        "ci_hi": hi,
        "n_items": len(rows),
        "n_available": len(values),
        "n_missing_predictions": sum(row.get("prediction_normalized") is None for row in rows),
    }


def aggregate_scores(scored_records, metric_names=METRIC_NAMES):
    groups = {}
    for record in scored_records:
        groups.setdefault((record["model"], record["condition"], record["n"]), []).append(record)
    rows = []
    for (model, condition, n), items in sorted(groups.items()):
        first = items[0]
        for metric in metric_names:
            summary = summarize_group(items, metric, (model, condition, n, metric))
            rows.append({
                "family": first["family"], "model": model, "params_b": first["params_b"],
                "condition": condition, "n": n, "metric": metric, **summary,
            })
    return rows


def position_indicators(record):
    pred = record["prediction_normalized"]
    gold = record["gold"]
    return {
        position: int(pred is not None and len(pred) >= position and pred[-position] == gold[-position])
        for position in range(1, len(gold) + 1)
    }


def aggregate_position_scores(scored_records):
    groups = {}
    meta = {}
    for record in scored_records:
        key = (record["model"], record["condition"])
        meta[key] = record
        for position, hit in position_indicators(record).items():
            groups.setdefault((*key, position), []).append(hit)
    rows = []
    for (model, condition, position), hits in sorted(groups.items()):
        first = meta[(model, condition)]
        lo, hi = bootstrap_ci(hits, group_seed("position", model, condition, position))
        rows.append({
            "family": first["family"], "model": model, "params_b": first["params_b"],
            "condition": condition, "position": position, "mean": float(np.mean(hits)),
            "ci_lo": lo, "ci_hi": hi, "n_items": len(hits),
        })
    return rows


def aggregate_carry_scores(scored_records):
    groups = {}
    for record in scored_records:
        key = (record["model"], record["condition"], record["n"], record["n_carries"])
        groups.setdefault(key, []).append(record)
    rows = []
    for (model, condition, n, n_carries), items in sorted(groups.items()):
        first = items[0]
        summary = summarize_group(
            items, "exact_match", (model, condition, n, "carries", n_carries)
        )
        rows.append({
            "family": first["family"], "model": model, "params_b": first["params_b"],
            "condition": condition, "n": n, "n_carries": n_carries, **summary,
        })
    return rows


def load_model_runtime(model_name, dtype="float16"):
    """Load one causal LM and tokenizer; torch/transformers imported lazily."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = MODEL_REGISTRY[model_name]
    revision = None if spec.get("revision") in (None, "", "unknown") else spec["revision"]
    tokenizer = AutoTokenizer.from_pretrained(spec["checkpoint"], revision=revision)
    torch_dtype = getattr(torch, dtype)

    def _load(**extra):
        try:
            return AutoModelForCausalLM.from_pretrained(
                spec["checkpoint"], revision=revision, dtype=torch_dtype, **extra
            )
        except TypeError:  # transformers 4.x
            return AutoModelForCausalLM.from_pretrained(
                spec["checkpoint"], revision=revision, torch_dtype=torch_dtype, **extra
            )

    try:
        model = _load(device_map="auto")
    except (ImportError, ValueError):
        model = _load()
        model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    return model, tokenizer


def mlx_model_dir(model_name):
    """Cached local MLX conversion directory (outside the repository)."""
    return Path.home() / ".cache" / "llm_abilities" / "mlx" / model_name


def load_mlx_runtime(model_name, q_bits=8):
    """Load an 8-bit quantized causal LM via MLX; dependencies imported lazily."""
    import mlx_lm

    spec = MODEL_REGISTRY[model_name]
    target = mlx_model_dir(model_name)
    if not (target / "config.json").exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable, "-m", "mlx_lm", "convert",
                "--hf-path", spec["checkpoint"],
                "--mlx-path", str(target),
                "-q", "--q-bits", str(q_bits),
            ],
            check=True,
        )
    return mlx_lm.load(str(target))


def generate_answer_mlx(model, tokenizer, prompt, max_new_tokens=40):
    """Greedy MLX continuation, cut at the first actual newline."""
    import mlx.core as mx
    from mlx_lm.generate import make_prompt_cache

    stop_ids = {tokenizer.eos_token_id}
    stop_ids.update(tokenizer.encode("\n", add_special_tokens=False))
    stop_ids.discard(tokenizer.eos_token_id)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    generated = []
    cache = make_prompt_cache(model)
    for step in range(max_new_tokens):
        inp = mx.array(prompt_ids) if step == 0 else mx.array([generated[-1]])
        logits = model(inp[None], cache=cache)
        nxt = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        if nxt in stop_ids:
            break
        generated.append(nxt)
    text = tokenizer.decode(generated, skip_special_tokens=False)
    cut = text.find("\n")
    return text[:cut] if cut != -1 else text


def gold_token_scores_mlx(model, tokenizer, prompt, gold):
    """Teacher-forced MLX log-probabilities of `" " + gold + "\\n"`."""
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    answer_text = " " + str(gold) + "\n"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt + answer_text, add_special_tokens=False)
    if full_ids[: len(prompt_ids)] == prompt_ids:
        context_ids, answer_ids = prompt_ids, full_ids[len(prompt_ids) :]
    else:
        context_ids = prompt_ids
        answer_ids = tokenizer.encode(answer_text, add_special_tokens=False)
    logits = model(mx.array([context_ids + answer_ids]))
    start = len(context_ids) - 1
    selected = logits[0, start : start + len(answer_ids)].astype(mx.float32)
    log_probs = nn.log_softmax(selected, axis=-1)
    picked = np.asarray(
        log_probs[mx.arange(len(answer_ids)), mx.array(answer_ids)]
    ).tolist()
    strings = [tokenizer.decode([tid], skip_special_tokens=False) for tid in answer_ids]
    return {
        "answer_text": "".join(strings),
        "answer_token_strings": strings,
        "answer_token_logprobs": [float(v) for v in picked],
        "gold_logprob_sum": float(sum(picked)),
    }


def generate_answer(model, tokenizer, prompt, max_new_tokens=40):
    """Greedy continuation, cut at the first actual newline."""
    import torch

    stop_ids = [tokenizer.eos_token_id]
    stop_ids += [
        tid for tid in tokenizer.encode("\n", add_special_tokens=False)
        if tid != tokenizer.eos_token_id
    ]
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=stop_ids,
        )
    continuation = output[0, inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(continuation, skip_special_tokens=False)
    cut = text.find("\n")
    return text[:cut] if cut != -1 else text


def gold_token_scores(model, tokenizer, prompt, gold):
    """Teacher-forced log-probabilities of `" " + gold + "\\n"` conditioned on prompt."""
    import torch
    import torch.nn.functional as F

    answer_text = " " + str(gold) + "\n"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt + answer_text, add_special_tokens=False)
    if full_ids[: len(prompt_ids)] == prompt_ids:
        context_ids, answer_ids = prompt_ids, full_ids[len(prompt_ids) :]
    else:
        context_ids = prompt_ids
        answer_ids = tokenizer.encode(answer_text, add_special_tokens=False)
        full_ids = context_ids + answer_ids
    input_ids = torch.tensor([full_ids], device=model.device)
    logits = model(input_ids=input_ids).logits[0]
    start = len(context_ids) - 1
    selected = logits[start : start + len(answer_ids)].float()
    log_probs = F.log_softmax(selected, dim=-1)
    target = torch.tensor(answer_ids, device=model.device)
    picked = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1).tolist()
    strings = [tokenizer.decode([tid], skip_special_tokens=False) for tid in answer_ids]
    return {
        "answer_text": "".join(strings),
        "answer_token_strings": strings,
        "answer_token_logprobs": [float(v) for v in picked],
        "gold_logprob_sum": float(sum(picked)),
    }


def make_run_row(question, condition, model_name, prompt, response, gold_scores):
    spec = MODEL_REGISTRY[model_name]
    generation = STUDY["generation"]
    return {
        "model": model_name,
        "family": spec["family"],
        "checkpoint": spec["checkpoint"],
        "params_b": spec["parameters"] / 1e9,
        "task_id": question["task_id"],
        "condition": condition,
        "n": question["n"],
        "a": question["a"],
        "b": question["b"],
        "gold": question["gold"],
        "prompt_variant": prompt_variant(prompt),
        "prompt": prompt,
        "raw": response,
        "decoding": generation["decoding"],
        "max_new_tokens": generation["max_new_tokens"],
        "dtype": generation["dtype"],
        "quant": spec.get("quant", generation["quant"]),
        "answer_text": gold_scores["answer_text"],
        "answer_token_strings": gold_scores["answer_token_strings"],
        "answer_token_logprobs": gold_scores["answer_token_logprobs"],
        "gold_logprob_sum": gold_scores["gold_logprob_sum"],
    }


def save_model_csv(rows, model):
    """Atomically write one model's two active CSV files in its family folder."""
    spec = MODEL_REGISTRY[model]
    directory = family_dir(spec["family"])
    directory.mkdir(parents=True, exist_ok=True)
    part = sorted(rows, key=lambda r: (r["condition"], r["n"], r["task_id"]))
    answers_path = answer_csv_path(model)
    tokens_path = token_csv_path(model)
    tmp_answers = answers_path.with_suffix(".csv.tmp")
    tmp_tokens = tokens_path.with_suffix(".csv.tmp")

    with open(tmp_answers, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ANSWER_CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in part:
            out = {key: row.get(key) for key in ANSWER_CSV_COLUMNS}
            if out.get("raw") is None:
                out["raw"] = row.get("response")
            out["family"] = spec["family"]
            out["checkpoint"] = spec["checkpoint"]
            out["params_b"] = spec["parameters"] / 1e9
            writer.writerow(out)

    with open(tmp_tokens, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TOKEN_CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in part:
            tokens = row.get("answer_token_strings") or []
            logprobs = row.get("answer_token_logprobs") or []
            for index, (token, logprob) in enumerate(zip(tokens, logprobs)):
                writer.writerow({
                    "model": model,
                    "task_id": row["task_id"], "condition": row["condition"],
                    "token_index": index, "token": token, "logprob": logprob,
                })

    tmp_answers.replace(answers_path)
    tmp_tokens.replace(tokens_path)
    return answers_path, tokens_path
