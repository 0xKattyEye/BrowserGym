"""
Evaluation for two strings or list of strings.
Code taken from the DROP benchmark - https://github.com/allenai/allennlp-reading-comprehension/blob/master/allennlp_rc/eval/drop_eval.py
"""

from collections import defaultdict
import re
import string
from typing import List, Optional, Set, Tuple, Union

import numpy as np
from scipy.optimize import linear_sum_assignment

_ARTICLE_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_ARTICLES = frozenset(("a", "an", "the"))
_INF_NAN_STRINGS = frozenset(("inf", "infinity", "nan"))
_PUNC_TABLE = str.maketrans("", "", string.punctuation)


# From here through _normalize_answer was originally copied from:
# https://worksheets.codalab.org/rest/bundles/0x6b567e1cf2e041ec80d7098f031c5c9e/contents/blob/
# Then cleaned up and modified a bit.
def _remove_articles(text: str) -> str:
    return _ARTICLE_RE.sub(" ", text)


def _white_space_fix(text: str) -> str:
    return " ".join(text.split())


EXCLUDE = set(string.punctuation)


def _is_number(text: str) -> bool:
    if not text:
        return False
    c0 = text[0]
    if (
        ("0" <= c0 <= "9")
        or c0 in "+-."
        or (c0 >= "\x80" and c0.isdecimal())
        or text in _INF_NAN_STRINGS
    ):
        try:
            float(text)
            return True
        except ValueError:
            return False
    return False


def _remove_punc(text: str) -> str:
    if not _is_number(text):
        return text.translate(_PUNC_TABLE)
    else:
        return text


def _lower(text: str) -> str:
    return text.lower()


def _tokenize(text: str) -> List[str]:
    return text.replace("-", " ").split(" ")


def _normalize_answer(text: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    if not text:
        return ""

    lowered = text.replace("-", " ").lower()
    has_dot = "." in lowered
    has_plus = "+" in lowered
    inf_nan = _INF_NAN_STRINGS
    articles = _ARTICLES

    if not has_dot and not has_plus:
        # Whole-string C-level punctuation removal and whitespace collapse:
        # no token can contain '.' or '+', so all punctuation is stripped in C.
        cleaned = lowered.translate(_PUNC_TABLE)
        if not cleaned.strip():
            return ""
        tokens = cleaned.split()
        if cleaned.isascii() and cleaned.isprintable():
            parts: List[str] = []
            for tok in tokens:
                c0 = tok[0]
                if ("0" <= c0 <= "9") or (c0 >= "\x80" and c0.isdecimal()) or tok in inf_nan:
                    try:
                        parts.append(str(float(tok)))
                        continue
                    except ValueError:
                        pass
                if tok not in articles:
                    parts.append(tok)
            return " ".join(parts)

        # Non-ASCII or control whitespace present: run article regex once at end.
        parts = []
        for tok in tokens:
            c0 = tok[0]
            if ("0" <= c0 <= "9") or (c0 >= "\x80" and c0.isdecimal()) or tok in inf_nan:
                try:
                    parts.append(str(float(tok)))
                    continue
                except ValueError:
                    pass
            parts.append(tok)
        return " ".join(_ARTICLE_RE.sub(" ", " ".join(parts)).split())

    # Path when '.' or '+' appears in the string: preserve original token
    # boundaries so punctuation adjacent to numbers (e.g. "(+3.5,", "$5.00")
    # matches upstream's exact per-token _is_number -> _remove_punc semantics.
    punc_table = _PUNC_TABLE
    parts = []
    for tok in lowered.split():
        c0 = tok[0]
        if tok.isalnum():
            if ("0" <= c0 <= "9") or (c0 >= "\x80" and c0.isdecimal()) or tok in inf_nan:
                try:
                    parts.append(str(float(tok)))
                    continue
                except ValueError:
                    pass
            if tok not in articles:
                parts.append(tok)
            continue

        if ("0" <= c0 <= "9") or c0 in "+-." or (c0 >= "\x80" and c0.isdecimal()) or tok in inf_nan:
            try:
                parts.append(str(float(tok)))
                continue
            except ValueError:
                pass
        tok = tok.translate(punc_table)
        if not tok:
            continue
        c0 = tok[0]
        if ("0" <= c0 <= "9") or c0 in "+-." or (c0 >= "\x80" and c0.isdecimal()) or tok in inf_nan:
            try:
                parts.append(str(float(tok)))
                continue
            except ValueError:
                pass
        if tok not in articles:
            parts.append(tok)

    if not parts:
        return ""
    normalized = " ".join(parts)
    if not normalized.isascii() or not normalized.isprintable():
        normalized = " ".join(_ARTICLE_RE.sub(" ", normalized).split())
    return normalized


def _normalize_number(text: str) -> str:
    if _is_number(text):
        return str(float(text))
    else:
        return text


def _extract_numbers(bag: Set[str]) -> Optional[Set[str]]:
    nums: Optional[Set[str]] = None
    inf_nan = _INF_NAN_STRINGS
    for word in bag:
        if not word:
            continue
        c0 = word[0]
        if (
            ("0" <= c0 <= "9")
            or c0 in "+-."
            or (c0 >= "\x80" and c0.isdecimal())
            or word in inf_nan
        ):
            try:
                float(word)
            except ValueError:
                continue
            if nums is None:
                nums = {word}
            else:
                nums.add(word)
    return nums


def _answer_to_bags(
    answer: Union[str, List[str], Tuple[str, ...]],
) -> Tuple[List[str], List[Set[str]]]:
    if isinstance(answer, (list, tuple)):
        raw_spans = answer
    else:
        raw_spans = [answer]
    normalized_spans: List[str] = []
    token_bags: List[Set[str]] = []
    for raw_span in raw_spans:
        normalized_span = _normalize_answer(raw_span)
        normalized_spans.append(normalized_span)
        token_bags.append(set(normalized_span.split()))
    return normalized_spans, token_bags


def _f1_from_intersection(inter: int, pred_len: int, gold_len: int) -> float:
    if inter == 0:
        return 1.0 if (pred_len == 0 and gold_len == 0) else 0.0
    precision = inter / float(pred_len)
    recall = inter / float(gold_len)
    return (2.0 * precision * recall) / (precision + recall)


def _compute_f1(predicted_bag: Set[str], gold_bag: Set[str]) -> float:
    intersection = len(gold_bag.intersection(predicted_bag))
    if not predicted_bag:
        precision = 1.0
    else:
        precision = intersection / float(len(predicted_bag))
    if not gold_bag:
        recall = 1.0
    else:
        recall = intersection / float(len(gold_bag))
    f1 = (
        (2 * precision * recall) / (precision + recall)
        if not (precision == 0.0 and recall == 0.0)
        else 0.0
    )
    return f1


def _match_numbers_if_present(gold_bag: Set[str], predicted_bag: Set[str]) -> bool:
    gold_numbers = _extract_numbers(gold_bag)
    if gold_numbers is None:
        return True
    predicted_numbers = _extract_numbers(predicted_bag)
    if predicted_numbers is None:
        return False
    return not gold_numbers.isdisjoint(predicted_numbers)


def _solve_bags_total_weight(
    predicted: List[Set[str]],
    gold: List[Set[str]],
) -> float:
    """Compute the exact maximum bipartite alignment F1 sum for token bags."""
    num_gold = len(gold)
    num_pred = len(predicted)
    if num_gold == 0 or num_pred == 0:
        return 0.0

    gold_nums: List[Optional[Set[str]]] = [_extract_numbers(bag) for bag in gold]
    pred_nums: List[Optional[Set[str]]] = [_extract_numbers(bag) for bag in predicted]

    # 1D fast paths (no 2D numpy allocation or linear_sum_assignment needed)
    if num_gold == 1:
        g_bag = gold[0]
        g_len = len(g_bag)
        g_nums = gold_nums[0]
        best = 0.0
        if g_nums is None:
            for p_bag in predicted:
                p_len = len(p_bag)
                if g_len == 0:
                    if p_len == 0:
                        return 1.0
                    continue
                if p_len == 0:
                    continue
                inter = len(g_bag & p_bag) if g_len <= p_len else len(p_bag & g_bag)
                if inter:
                    if inter == g_len == p_len:
                        return 1.0
                    precision = inter / float(p_len)
                    recall = inter / float(g_len)
                    f1 = (2.0 * precision * recall) / (precision + recall)
                    if f1 > best:
                        best = f1
        else:
            for p_idx, p_bag in enumerate(predicted):
                p_nums = pred_nums[p_idx]
                if p_nums is None or g_nums.isdisjoint(p_nums):
                    continue
                p_len = len(p_bag)
                if g_len == 0 or p_len == 0:
                    continue
                inter = len(g_bag & p_bag) if g_len <= p_len else len(p_bag & g_bag)
                if inter:
                    if inter == g_len == p_len:
                        return 1.0
                    precision = inter / float(p_len)
                    recall = inter / float(g_len)
                    f1 = (2.0 * precision * recall) / (precision + recall)
                    if f1 > best:
                        best = f1
        return best

    if num_pred == 1:
        p_bag = predicted[0]
        p_len = len(p_bag)
        p_nums = pred_nums[0]
        best = 0.0
        for g_idx, g_bag in enumerate(gold):
            g_nums = gold_nums[g_idx]
            if g_nums is not None and (p_nums is None or g_nums.isdisjoint(p_nums)):
                continue
            g_len = len(g_bag)
            if g_len == 0 and p_len == 0:
                return 1.0
            if g_len == 0 or p_len == 0:
                continue
            inter = len(p_bag & g_bag) if p_len <= g_len else len(g_bag & p_bag)
            if inter:
                if inter == g_len == p_len:
                    return 1.0
                precision = inter / float(p_len)
                recall = inter / float(g_len)
                f1 = (2.0 * precision * recall) / (precision + recall)
                if f1 > best:
                    best = f1
        return best

    # Exact upper-bound optimality certificate: if every element on the smaller
    # side matches an identical bag (F1 == 1.0) with compatible numbers, the
    # matching achieves the theoretical maximum min(G, P) * 1.0.
    if num_gold <= num_pred:
        pred_by_bag: dict[frozenset[str], List[int]] = defaultdict(list)
        for p_idx, p_bag in enumerate(predicted):
            pred_by_bag[frozenset(p_bag)].append(p_idx)
        used_pred = [False] * num_pred
        matched = 0
        for g_idx, g_bag in enumerate(gold):
            candidates = pred_by_bag.get(frozenset(g_bag))
            if not candidates:
                break
            g_nums = gold_nums[g_idx]
            found = False
            for p_idx in candidates:
                if not used_pred[p_idx]:
                    if g_nums is None or (
                        pred_nums[p_idx] is not None and not g_nums.isdisjoint(pred_nums[p_idx])
                    ):
                        used_pred[p_idx] = True
                        found = True
                        break
            if not found:
                break
            matched += 1
        if matched == num_gold:
            return float(num_gold)
        del pred_by_bag
    else:
        gold_by_bag: dict[frozenset[str], List[int]] = defaultdict(list)
        for g_idx, g_bag in enumerate(gold):
            gold_by_bag[frozenset(g_bag)].append(g_idx)
        used_gold = [False] * num_gold
        matched = 0
        for p_idx, p_bag in enumerate(predicted):
            candidates = gold_by_bag.get(frozenset(p_bag))
            if not candidates:
                break
            p_nums = pred_nums[p_idx]
            found = False
            for g_idx in candidates:
                if not used_gold[g_idx]:
                    if p_nums is None or (
                        gold_nums[g_idx] is not None and not gold_nums[g_idx].isdisjoint(p_nums)
                    ):
                        used_gold[g_idx] = True
                        found = True
                        break
            if not found:
                break
            matched += 1
        if matched == num_pred:
            return float(num_pred)
        del gold_by_bag

    gold_lens = [len(bag) for bag in gold]
    pred_lens = [len(bag) for bag in predicted]

    # Build number inverted index only if any gold bag has numbers
    has_gold_nums = any(x is not None for x in gold_nums)
    has_gold_without_nums = any(x is None for x in gold_nums)

    num_to_preds: dict[str, List[int]] = {}
    if has_gold_nums:
        num_to_preds = defaultdict(list)
        for p_idx, p_nums in enumerate(pred_nums):
            if p_nums is not None:
                for num in p_nums:
                    num_to_preds[num].append(p_idx)

    tok_to_preds: dict[str, List[int]] = {}
    empty_preds: List[int] = []
    use_sparse = True
    if has_gold_without_nums:
        tok_to_preds = defaultdict(list)
        total_postings = 0
        posting_budget = 32 * (num_gold + num_pred)
        for p_idx, p_bag in enumerate(predicted):
            if not p_bag:
                empty_preds.append(p_idx)
                continue
            total_postings += len(p_bag)
            if total_postings > posting_budget:
                use_sparse = False
                break
            for tok in p_bag:
                tok_to_preds[tok].append(p_idx)

    if use_sparse:
        g_adj: List[List[Tuple[int, float]]] = [[] for _ in range(num_gold)]
        seen = [-1] * num_pred
        has_edge = [False] * num_pred
        # Disjoint-set union over gold vertices [0..num_gold-1] and pred
        # vertices [num_gold..num_gold+num_pred-1] so we never duplicate edges
        # into a reverse p_adj list.
        parent = list(range(num_gold + num_pred))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for g_idx, g_bag in enumerate(gold):
            g_nums = gold_nums[g_idx]
            g_len = gold_lens[g_idx]
            stamp = g_idx

            if g_nums is not None:
                for num in g_nums:
                    for p_idx in num_to_preds.get(num, ()):
                        if seen[p_idx] == stamp:
                            continue
                        seen[p_idx] = stamp
                        p_bag = predicted[p_idx]
                        p_len = pred_lens[p_idx]
                        if g_len == 0 or p_len == 0 or g_bag.isdisjoint(p_bag):
                            continue
                        inter = len(g_bag & p_bag) if g_len <= p_len else len(p_bag & g_bag)
                        if inter:
                            if inter == g_len == p_len:
                                f1 = 1.0
                            else:
                                precision = inter / float(p_len)
                                recall = inter / float(g_len)
                                f1 = (2.0 * precision * recall) / (precision + recall)
                            g_adj[g_idx].append((p_idx, f1))
                            has_edge[p_idx] = True
                            rg = _find(g_idx)
                            rp = _find(num_gold + p_idx)
                            if rg != rp:
                                parent[rp] = rg
            elif g_len == 0:
                for p_idx in empty_preds:
                    g_adj[g_idx].append((p_idx, 1.0))
                    has_edge[p_idx] = True
                    rg = _find(g_idx)
                    rp = _find(num_gold + p_idx)
                    if rg != rp:
                        parent[rp] = rg
            else:
                for tok in g_bag:
                    for p_idx in tok_to_preds.get(tok, ()):
                        if seen[p_idx] == stamp:
                            continue
                        seen[p_idx] = stamp
                        p_bag = predicted[p_idx]
                        p_len = pred_lens[p_idx]
                        if g_bag.isdisjoint(p_bag):
                            continue
                        inter = len(g_bag & p_bag) if g_len <= p_len else len(p_bag & g_bag)
                        if inter == g_len == p_len:
                            f1 = 1.0
                        else:
                            precision = inter / float(p_len)
                            recall = inter / float(g_len)
                            f1 = (2.0 * precision * recall) / (precision + recall)
                        g_adj[g_idx].append((p_idx, f1))
                        has_edge[p_idx] = True
                        rg = _find(g_idx)
                        rp = _find(num_gold + p_idx)
                        if rg != rp:
                            parent[rp] = rg

        # Group active gold and pred indices by connected-component root.
        comp_g_map: dict[int, List[int]] = {}
        comp_p_map: dict[int, List[int]] = {}
        for g_idx in range(num_gold):
            if g_adj[g_idx]:
                root = _find(g_idx)
                if root in comp_g_map:
                    comp_g_map[root].append(g_idx)
                else:
                    comp_g_map[root] = [g_idx]
        for p_idx in range(num_pred):
            if has_edge[p_idx]:
                root = _find(num_gold + p_idx)
                if root in comp_p_map:
                    comp_p_map[root].append(p_idx)
                else:
                    comp_p_map[root] = [p_idx]

        total_weight = 0.0
        for root, comp_g in comp_g_map.items():
            comp_p = comp_p_map.get(root)
            if not comp_p:
                continue
            cg_len = len(comp_g)
            cp_len = len(comp_p)
            if cg_len == 1:
                best_w = 0.0
                for _, w in g_adj[comp_g[0]]:
                    if w > best_w:
                        best_w = w
                total_weight += best_w
            elif cp_len == 1:
                p_only = comp_p[0]
                best_w = 0.0
                for g_id in comp_g:
                    for p_id, w in g_adj[g_id]:
                        if p_id == p_only and w > best_w:
                            best_w = w
                total_weight += best_w
            elif cg_len == 2 and cp_len == 2:
                p0, p1 = comp_p[0], comp_p[1]
                w00 = w01 = w10 = w11 = 0.0
                for p_id, w in g_adj[comp_g[0]]:
                    if p_id == p0:
                        w00 = w
                    elif p_id == p1:
                        w01 = w
                for p_id, w in g_adj[comp_g[1]]:
                    if p_id == p0:
                        w10 = w
                    elif p_id == p1:
                        w11 = w
                m1 = w00 + w11
                m2 = w01 + w10
                total_weight += m1 if m1 >= m2 else m2
            else:
                p_local = {p_id: idx for idx, p_id in enumerate(comp_p)}
                rows = [[0.0] * cp_len for _ in range(cg_len)]
                for r, g_id in enumerate(comp_g):
                    row = rows[r]
                    for p_id, w in g_adj[g_id]:
                        row[p_local[p_id]] = w
                sub = np.array(rows, dtype=np.float64)
                row_ind, col_ind = linear_sum_assignment(-sub)
                total_weight += float(sub[row_ind, col_ind].sum())

        return total_weight

    # Dense fallback (high-cardinality shared tokens across most bags)
    scores = np.zeros((num_gold, num_pred), dtype=np.float64)
    for g_idx, g_bag in enumerate(gold):
        g_nums = gold_nums[g_idx]
        g_len = gold_lens[g_idx]
        if g_nums is not None:
            for p_idx, p_bag in enumerate(predicted):
                p_nums = pred_nums[p_idx]
                if p_nums is None or g_nums.isdisjoint(p_nums):
                    continue
                p_len = pred_lens[p_idx]
                if g_len == 0 or p_len == 0:
                    continue
                inter = len(g_bag & p_bag) if g_len <= p_len else len(p_bag & g_bag)
                if inter:
                    precision = inter / float(p_len)
                    recall = inter / float(g_len)
                    scores[g_idx, p_idx] = (2.0 * precision * recall) / (precision + recall)
        elif g_len == 0:
            for p_idx in empty_preds:
                scores[g_idx, p_idx] = 1.0
        else:
            for p_idx, p_bag in enumerate(predicted):
                p_len = pred_lens[p_idx]
                if p_len == 0:
                    continue
                inter = len(g_bag & p_bag) if g_len <= p_len else len(p_bag & g_bag)
                if inter:
                    precision = inter / float(p_len)
                    recall = inter / float(g_len)
                    scores[g_idx, p_idx] = (2.0 * precision * recall) / (precision + recall)

    row_ind, col_ind = linear_sum_assignment(-scores)
    return float(scores[row_ind, col_ind].sum())


def _align_bags(predicted: List[Set[str]], gold: List[Set[str]]) -> np.ndarray:
    """
    Takes gold and predicted answer sets and first finds the optimal 1-1 alignment
    between them and gets maximum metric values over all the answers.
    """
    num_gold = len(gold)
    num_pred = len(predicted)
    max_scores = np.zeros(max(num_gold, num_pred), dtype=np.float64)
    if num_gold == 0 or num_pred == 0:
        return max_scores

    gold_nums: List[Optional[Set[str]]] = [_extract_numbers(bag) for bag in gold]
    pred_nums: List[Optional[Set[str]]] = [_extract_numbers(bag) for bag in predicted]
    gold_lens = [len(bag) for bag in gold]
    pred_lens = [len(bag) for bag in predicted]

    if num_gold * num_pred <= 4096:
        scores = np.zeros((num_gold, num_pred), dtype=np.float64)
        for g_idx, g_bag in enumerate(gold):
            g_nums = gold_nums[g_idx]
            g_len = gold_lens[g_idx]
            for p_idx, p_bag in enumerate(predicted):
                if g_nums is not None and (
                    pred_nums[p_idx] is None or g_nums.isdisjoint(pred_nums[p_idx])
                ):
                    continue
                p_len = pred_lens[p_idx]
                if g_len == 0 and p_len == 0:
                    scores[g_idx, p_idx] = 1.0
                elif g_len > 0 and p_len > 0:
                    inter = len(g_bag & p_bag) if g_len <= p_len else len(p_bag & g_bag)
                    if inter:
                        precision = inter / float(p_len)
                        recall = inter / float(g_len)
                        scores[g_idx, p_idx] = (2.0 * precision * recall) / (precision + recall)
        row_ind, col_ind = linear_sum_assignment(-scores)
        for row, column in zip(row_ind, col_ind):
            max_scores[row] = max(max_scores[row], scores[row, column])
        return max_scores

    total_w = _solve_bags_total_weight(predicted, gold)
    max_scores[0] = total_w
    return max_scores


def get_metrics(
    predicted: Union[str, List[str], Tuple[str, ...]],
    gold: Union[str, List[str], Tuple[str, ...]],
) -> Tuple[float, float]:
    """
    Takes a predicted answer and a gold answer (that are both either a string or a list of
    strings), and returns exact match and the DROP F1 metric for the prediction.  If you are
    writing a script for evaluating objects in memory (say, the output of predictions during
    validation, or while training), this is the function you want to call, after using
    :func:`answer_json_to_strings` when reading the gold answer from the released data file.
    """
    predicted_norm, predicted_bags = _answer_to_bags(predicted)
    gold_norm, gold_bags = _answer_to_bags(gold)

    if set(predicted_norm) == set(gold_norm) and len(predicted_norm) == len(gold_norm):
        exact_match = 1.0
    else:
        exact_match = 0.0

    denom = max(len(gold_bags), len(predicted_bags))
    if denom == 0:
        f1 = np.nan
    else:
        f1 = _solve_bags_total_weight(predicted_bags, gold_bags) / denom
    f1 = round(f1, 2)
    return exact_match, f1


def evaluate_strings(prediction, gold):
    if type(prediction) != list and type(prediction) != str:
        prediction = str(prediction)
    if type(gold) != list and type(gold) != str:
        gold = str(gold)
    try:
        _, predicted_bags = _answer_to_bags(prediction)
        _, gold_bags = _answer_to_bags(gold)
        denom = max(len(gold_bags), len(predicted_bags))
        if denom == 0:
            f1 = np.nan
        else:
            f1 = _solve_bags_total_weight(predicted_bags, gold_bags) / denom
    except Exception:
        f1 = 0.0
    return f1
