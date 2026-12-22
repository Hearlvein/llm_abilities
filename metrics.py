"""Metric functions for the LLM addition study.

The four reported metrics are:
- exact_match
- digit_accuracy
- edit_similarity
- gold_logprob_per_digit

This module has no torch/transformers dependency.
"""


def normalize_number(value):
    """Canonical numeric string: remove commas/whitespace, normalize sign/zeros.

    Returns None for missing/non-numeric values. Keeps a leading '-' and preserves
    negative zero as '0'.
    """
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    sign = "-" if text.startswith("-") else ""
    digits = text.lstrip("+-")
    if not digits or not digits.isdigit():
        return None
    digits = digits.lstrip("0") or "0"
    return "0" if digits == "0" else sign + digits


def levenshtein_distance(left, right):
    """Levenshtein edit distance between two strings."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, 1):
        current = [i]
        for j, char_right in enumerate(right, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_left != char_right),
                )
            )
        previous = current
    return previous[-1]


def exact_match(prediction, gold):
    """1/0 equality after numeric normalization."""
    return normalize_number(prediction) == normalize_number(gold)


def digit_accuracy(prediction, gold):
    """Right-aligned digit accuracy over the longer canonical numeric string.

    Missing predictions score 0.0.
    """
    pred = normalize_number(prediction)
    answer = normalize_number(gold)
    if pred is None or answer is None:
        return 0.0
    length = max(len(pred), len(answer))
    overlap = min(len(pred), len(answer))
    matches = sum(pred[-i] == answer[-i] for i in range(1, overlap + 1))
    return matches / length


def edit_similarity(prediction, gold):
    """1 - Levenshtein(prediction, gold) / max(length) on canonical strings.

    Missing predictions score 0.0.
    """
    pred = normalize_number(prediction)
    answer = normalize_number(gold)
    if pred is None or answer is None:
        return 0.0
    length = max(len(pred), len(answer))
    if length == 0:
        return 1.0
    return 1.0 - levenshtein_distance(pred, answer) / length


def gold_logprob_per_digit(record, gold=None):
    """Mean log-probability per digit of the teacher-forced gold answer.

    Uses only digit-containing tokens from the saved gold answer tokenization;
    the newline/terminator is excluded. Returns None when token/logprob data is
    missing or inconsistent.
    """
    tokens = record.get("answer_token_strings")
    logprobs = record.get("answer_token_logprobs")
    answer_text = record.get("answer_text")
    gold = normalize_number(gold if gold is not None else record.get("gold"))
    if not (tokens and logprobs and answer_text is not None and gold):
        return None
    if len(tokens) != len(logprobs) or "".join(tokens) != answer_text:
        return None
    if answer_text.strip() != gold:
        return None
    saved_sum = record.get("gold_logprob_sum")
    if saved_sum is not None and abs(sum(logprobs) - float(saved_sum)) > 1e-5:
        return None
    digit_logprob = sum(
        lp for token, lp in zip(tokens, logprobs) if any(ch.isdigit() for ch in token)
    )
    return digit_logprob / len(gold)
