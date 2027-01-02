import re
from typing import Callable, List, Set

import numpy as np
from scipy.optimize import linear_sum_assignment


_MULTI_COMMA_RE = re.compile(r"-?\d{1,3}(,\d{2,3})+(\.\d+)?")
_SINGLE_COMMA_RE = re.compile(r"(-?\d+),(\d+)(\.\d+)?")


def _align_bags(
    predicted: List[Set[str]],
    gold: List[Set[str]],
    method: Callable[[object, object], float],
) -> List[float]:
    """
    Takes gold and predicted answer sets and first finds the optimal 1-1 alignment
    between them and gets maximum metric values over all the answers.
    """
    n_gold = len(gold)
    n_pred = len(predicted)
    max_len = n_gold if n_gold >= n_pred else n_pred
    if n_gold == 0 or n_pred == 0:
        return np.zeros(max_len)

    if n_gold == 1:
        gold_item = gold[0]
        best_score = method(predicted[0], gold_item)
        if best_score != best_score:
            # Preserve exact ValueError behavior from linear_sum_assignment on NaN
            linear_sum_assignment(np.array([[-best_score]]))
        for j in range(1, n_pred):
            score = method(predicted[j], gold_item)
            if score != score:
                linear_sum_assignment(np.array([[-score]]))
            if score > best_score:
                best_score = score
        max_scores = np.zeros(max_len)
        if best_score > 0.0:
            max_scores[0] = best_score
        return max_scores

    if n_pred == 1:
        pred_item = predicted[0]
        best_score = method(pred_item, gold[0])
        if best_score != best_score:
            linear_sum_assignment(np.array([[-best_score]]))
        best_idx = 0
        for i in range(1, n_gold):
            score = method(pred_item, gold[i])
            if score != score:
                linear_sum_assignment(np.array([[-score]]))
            if score > best_score:
                best_score = score
                best_idx = i
        max_scores = np.zeros(max_len)
        if best_score > 0.0:
            max_scores[best_idx] = best_score
        return max_scores

    scores = np.zeros((n_gold, n_pred))
    for gold_index, gold_item in enumerate(gold):
        row = scores[gold_index]
        for pred_index, pred_item in enumerate(predicted):
            row[pred_index] = method(pred_item, gold_item)
    row_ind, col_ind = linear_sum_assignment(-scores)

    max_scores = np.zeros(max_len)
    max_scores[row_ind] = np.maximum(0.0, scores[row_ind, col_ind])
    return max_scores


def _fix_comma(number: str) -> str:
    """
    Disambiguates US thousands-separator commas from European decimal commas
    before passing a string to ``float()``.

    Rules (applied in order):

    * **Multiple commas** → strip all commas for a valid grouped number.
      ``"3,080,000"`` → ``"3080000"``, ``"12,34,567"`` → ``"1234567"``.
      Malformed values such as ``"1,2,3"`` are left unchanged.
    * **Single comma, group of exactly 3 digits after** → thousands separator;
      strip the comma.  ``"1,000"`` → ``"1000"``, ``"1,234"`` → ``"1234"``.
      An optional decimal part is also handled: ``"1,000.50"`` → ``"1000.50"``.
    * **Single comma, 1–2 digits after** → European decimal comma; replace
      with a period.  ``"14,2"`` → ``"14.2"``, ``"3,14"`` → ``"3.14"``
    * **Anything else** → return unchanged (non-numeric strings fall back to
      string comparison upstream).

    The function intentionally does *not* handle a single comma followed by
    4 or more digits (e.g. ``"1,0000"``), leaving those strings unchanged so
    that ``float()`` will reject them and the caller falls back gracefully.

    Args:
        number: a stripped string that may represent a numeric value.

    Returns:
        The string with commas adjusted, ready to pass to ``float()``.
    """
    c = number.find(",")
    if c == -1:
        return number

    if number.find(",", c + 1) != -1:
        # Multiple commas with valid grouping (e.g. "3,080,000", "12,34,567")
        if _MULTI_COMMA_RE.fullmatch(number):
            return number.replace(",", "")
        return number

    if c == 0:
        return number

    integer_part = number[:c]
    if integer_part.isdecimal():
        pass
    elif integer_part[0] == "-" and len(integer_part) > 1 and integer_part[1:].isdecimal():
        pass
    else:
        return number

    right = number[c + 1 :]
    dot = right.find(".")
    if dot == -1:
        dec_len = len(right)
        if dec_len == 0 or not right.isdecimal():
            return number
    else:
        dec_len = dot
        if (
            dec_len == 0
            or dot + 1 >= len(right)
            or not right[:dot].isdecimal()
            or not right[dot + 1 :].isdecimal()
        ):
            return number

    if integer_part == "0" or integer_part == "-0":
        # A zero integer part always indicates a decimal comma.
        return integer_part + "." + right
    if dec_len == 3:
        # Single comma + exactly 3 digits → thousands separator
        return integer_part + right
    if dec_len <= 2:
        # Single comma + 1–2 digits → European decimal comma
        return integer_part + "." + right
    return number
