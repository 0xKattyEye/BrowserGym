import math
from typing import Dict, Hashable, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .evaluate_numbers import distance_function_log
from .evaluate_strings import evaluate_strings
from .utils import _align_bags, _fix_comma

_EVALUATOR_BY_TYPE = {
    str: evaluate_strings,
    int: distance_function_log,
    float: distance_function_log,
    bool: evaluate_strings,
    list: evaluate_strings,
}


def calculate_f1_score(precision, recall):
    total = precision + recall
    if total == 0:
        return 0  # Handle the case to avoid division by zero
    return 2 * (precision * recall) / total


def _score_normalized_pair(pred_value, gold_value) -> float:
    pred_type = type(pred_value)
    if pred_type is not type(gold_value):
        return 0.0
    if pred_type is str:
        if pred_value == gold_value:
            return 1.0
        return evaluate_strings(pred_value, gold_value)
    if pred_type is float:
        if pred_value == gold_value and math.isfinite(pred_value):
            return 1.0
        return distance_function_log(pred_value, gold_value)
    if pred_type is bool:
        return 1.0 if pred_value == gold_value else 0.0
    if pred_type is list:
        return evaluate_strings(pred_value, gold_value)
    evaluator = _EVALUATOR_BY_TYPE.get(gold_value.__class__)
    if evaluator is None:
        evaluator = _EVALUATOR_BY_TYPE[gold_value.__class__]
    return evaluator(pred_value, gold_value)


def calc_recall(pred: Dict, gold: Dict, use_gold_for_eval: bool):
    n_gold = len(gold)
    if n_gold == 0:
        return float("nan")

    score_sum = 0.0
    for gold_key, gold_value in gold.items():
        if gold_key not in pred:
            continue
        gold_value = fix_number(gold_value)
        pred_value = fix_number(pred[gold_key])
        if type(pred_value) is not type(gold_value):
            continue
        score_sum += _score_normalized_pair(pred_value, gold_value)

    return score_sum / n_gold


def fix_number(number):
    t = type(number)
    if t is str:
        if "," not in number and "$" not in number and "%" not in number and "sqft" not in number:
            try:
                return float(number)
            except (ValueError, TypeError):
                stripped = number.strip()
                if len(stripped) != len(number):
                    try:
                        return float(stripped)
                    except (ValueError, TypeError):
                        return number
                return number
        copy_ans = " ".join(" ".join(" ".join(number.split("$")).split("%")).split("sqft")).strip()
        if "," in copy_ans:
            copy_ans = _fix_comma(copy_ans)
        try:
            return float(copy_ans)
        except (ValueError, TypeError):
            return number
    elif t is int:
        return float(number)
    else:
        return number


def evaluate_pair_of_dicts(pred: Dict, gold: Dict):
    gold_items = gold.items()
    pred_items = pred.items()
    n_pred = len(pred)
    n_gold = len(gold)
    if n_pred == 0 or n_gold == 0:
        return float("nan")

    shared_sum = 0.0
    if n_gold <= n_pred:
        for k, gv in gold_items:
            if k in pred:
                gv_norm = fix_number(gv)
                pv_norm = fix_number(pred[k])
                if type(pv_norm) is type(gv_norm):
                    shared_sum += _score_normalized_pair(pv_norm, gv_norm)
    else:
        for k, pv in pred_items:
            if k in gold:
                pv_norm = fix_number(pv)
                gv_norm = fix_number(gold[k])
                if type(pv_norm) is type(gv_norm):
                    shared_sum += _score_normalized_pair(pv_norm, gv_norm)

    if shared_sum == 0.0:
        return 0
    recall = shared_sum / n_gold
    precision = shared_sum / n_pred
    return calculate_f1_score(precision, recall)


def _prepare_dict(
    d: Dict,
) -> Tuple[int, Dict[Hashable, object]]:
    """Normalize all values of a dict once."""
    normalized: Dict[Hashable, object] = {k: fix_number(v) for k, v in d.items()}
    return len(d), normalized


def _solve_linear_components(
    n_gold: int,
    n_pred: int,
    adj: List[List[Tuple[int, float]]],
) -> float:
    """Solve maximum-weight bipartite matching over connected components of positive edges."""
    n_total = n_gold + n_pred
    parent = list(range(n_total))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g_idx, edges in enumerate(adj):
        for p_idx, _ in edges:
            rg = find(g_idx)
            rp = find(n_gold + p_idx)
            if rg != rp:
                parent[rp] = rg

    comp_gold: Dict[int, List[int]] = {}
    comp_pred: Dict[int, List[int]] = {}
    for g_idx in range(n_gold):
        r = find(g_idx)
        if r in comp_gold:
            comp_gold[r].append(g_idx)
        else:
            comp_gold[r] = [g_idx]
    for p_idx in range(n_pred):
        r = find(n_gold + p_idx)
        if r in comp_pred:
            comp_pred[r].append(p_idx)
        else:
            comp_pred[r] = [p_idx]

    total_score = 0.0
    for root, g_nodes in comp_gold.items():
        p_nodes = comp_pred.get(root)
        if not p_nodes:
            continue
        ng = len(g_nodes)
        np_ = len(p_nodes)
        if ng == 1:
            g0 = g_nodes[0]
            best = 0.0
            for _, w in adj[g0]:
                if w > best:
                    best = w
            total_score += best
        elif np_ == 1:
            p0 = p_nodes[0]
            best = 0.0
            for g_idx in g_nodes:
                for p_idx, w in adj[g_idx]:
                    if p_idx == p0 and w > best:
                        best = w
            total_score += best
        elif ng == 2 and np_ == 2:
            g0, g1 = g_nodes
            p0, p1 = p_nodes
            w00 = w01 = w10 = w11 = 0.0
            for p_idx, w in adj[g0]:
                if p_idx == p0:
                    w00 = w
                elif p_idx == p1:
                    w01 = w
            for p_idx, w in adj[g1]:
                if p_idx == p0:
                    w10 = w
                elif p_idx == p1:
                    w11 = w
            diag = w00 + w11
            anti = w01 + w10
            total_score += diag if diag >= anti else anti
        else:
            p_pos = {p_idx: idx for idx, p_idx in enumerate(p_nodes)}
            sub = np.zeros((ng, np_))
            for row_idx, g_idx in enumerate(g_nodes):
                row = sub[row_idx]
                for p_idx, w in adj[g_idx]:
                    row[p_pos[p_idx]] = w
            row_ind, col_ind = linear_sum_assignment(-sub)
            total_score += float(sub[row_ind, col_ind].sum())

    return total_score


def _evaluate_prepared_dense(
    prepared_pred: List[Tuple[int, Dict[Hashable, object]]],
    prepared_gold: List[Tuple[int, Dict[Hashable, object]]],
) -> float:
    n_gold = len(prepared_gold)
    n_pred = len(prepared_pred)
    scores = np.zeros((n_gold, n_pred))
    for g_idx, (g_len, g_vals) in enumerate(prepared_gold):
        row = scores[g_idx]
        for p_idx, (p_len, p_vals) in enumerate(prepared_pred):
            shared_sum = 0.0
            for k, gv in g_vals.items():
                if k in p_vals:
                    pv = p_vals[k]
                    if type(pv) is type(gv):
                        shared_sum += _score_normalized_pair(pv, gv)
            if shared_sum > 0.0:
                row[p_idx] = calculate_f1_score(shared_sum / p_len, shared_sum / g_len)

    row_ind, col_ind = linear_sum_assignment(-scores)
    max_len = n_gold if n_gold >= n_pred else n_pred
    max_scores = np.zeros(max_len)
    max_scores[row_ind] = np.maximum(0.0, scores[row_ind, col_ind])
    return float(np.average(max_scores))


def _try_dict_canonical_key(d: Dict) -> Tuple[Optional[frozenset], bool]:
    """Build a type-tagged canonical frozenset key for a dict in a single pass.

    Returns (canonical_key, ok_for_fast_path). ok_for_fast_path is False if the
    dict is empty, contains an unsupported value type, contains an empty list,
    or contains a non-finite float.
    """
    if len(d) == 0:
        return None, False
    items = []
    for k, v in d.items():
        t = type(v)
        if t is str or t is bool:
            nv = v
        elif t is int:
            nv = float(v)
            t = float
        elif t is float:
            if not math.isfinite(v):
                return None, False
            nv = v
        else:
            nv = fix_number(v)
            t = type(nv)
            if t not in _EVALUATOR_BY_TYPE or (t is list and len(nv) == 0):
                return None, False
            if t is float and not math.isfinite(nv):
                return None, False
            if t is list:
                return None, False
        items.append((k, t, nv))
    try:
        return frozenset(items), True
    except TypeError:
        return None, False


def _evaluate_dicts_1d(single: Dict, many: List[Dict], single_is_gold: bool) -> float:
    """Stream 1-against-N dict evaluation in O(K) extra memory."""
    if single_is_gold:
        pred_arg, gold_arg = many, [single]
    else:
        pred_arg, gold_arg = [single], many

    n_single = len(single)
    if n_single == 0:
        return np.average(_align_bags(pred_arg, gold_arg, evaluate_pair_of_dicts))

    single_norm: Dict[Hashable, object] = {}
    for k, v in single.items():
        nv = fix_number(v)
        t = type(nv)
        if t not in _EVALUATOR_BY_TYPE or (t is list and len(nv) == 0):
            return np.average(_align_bags(pred_arg, gold_arg, evaluate_pair_of_dicts))
        single_norm[k] = nv

    n_many = len(many)
    best = 0.0
    for d in many:
        if type(d) is not dict:
            return np.average(_align_bags(pred_arg, gold_arg, evaluate_pair_of_dicts))
        d_len = len(d)
        if d_len == 0:
            return np.average(_align_bags(pred_arg, gold_arg, evaluate_pair_of_dicts))
        shared_sum = 0.0
        for k, sv in single_norm.items():
            if k in d:
                dv = fix_number(d[k])
                if type(dv) is type(sv):
                    dv_t = type(dv)
                    if dv_t not in _EVALUATOR_BY_TYPE or (dv_t is list and len(dv) == 0):
                        return np.average(_align_bags(pred_arg, gold_arg, evaluate_pair_of_dicts))
                    if single_is_gold:
                        shared_sum += _score_normalized_pair(dv, sv)
                    else:
                        shared_sum += _score_normalized_pair(sv, dv)
        if shared_sum > 0.0:
            if single_is_gold:
                f1 = calculate_f1_score(shared_sum / d_len, shared_sum / n_single)
            else:
                f1 = calculate_f1_score(shared_sum / n_single, shared_sum / d_len)
            if f1 > best:
                best = f1

    return best / n_many


def evaluate_dicts(pred: List[Dict], gold: List[Dict]):
    if not (type(pred) == dict or len(pred) == 0 or (type(pred) == list and type(pred[0]) == dict)):
        return 0

    n_pred = len(pred)
    n_gold = len(gold)
    max_len = n_gold if n_gold >= n_pred else n_pred
    if n_pred == 0 or n_gold == 0:
        return np.average(np.zeros(max_len))

    if type(pred) is not list or type(gold) is not list:
        return np.average(_align_bags(pred, gold, evaluate_pair_of_dicts))

    # 1D streaming fast paths: O(K) extra memory, zero 2D matrix, zero Hungarian call
    if n_gold == 1:
        if type(gold[0]) is not dict:
            return np.average(_align_bags(pred, gold, evaluate_pair_of_dicts))
        return _evaluate_dicts_1d(gold[0], pred, single_is_gold=True)

    if n_pred == 1:
        if type(pred[0]) is not dict:
            return np.average(_align_bags(pred, gold, evaluate_pair_of_dicts))
        return _evaluate_dicts_1d(pred[0], gold, single_is_gold=False)

    # Zero-copy exact-match optimality certificate:
    # Stream the larger side into a multiset of type-tagged canonical keys, then
    # probe with the smaller side without retaining prepared copies of either side.
    if n_gold <= n_pred:
        smaller, larger = gold, pred
    else:
        smaller, larger = pred, gold
    min_len = len(smaller)

    larger_counts: Optional[Dict[frozenset, int]] = {}
    for d in larger:
        if type(d) is not dict:
            return np.average(_align_bags(pred, gold, evaluate_pair_of_dicts))
        ck, ok = _try_dict_canonical_key(d)
        if not ok:
            larger_counts = None
            break
        larger_counts[ck] = larger_counts.get(ck, 0) + 1

    if larger_counts is not None:
        matched = 0
        for d in smaller:
            if type(d) is not dict:
                return np.average(_align_bags(pred, gold, evaluate_pair_of_dicts))
            ck, ok = _try_dict_canonical_key(d)
            if not ok:
                break
            cnt = larger_counts.get(ck)
            if cnt:
                larger_counts[ck] = cnt - 1
                matched += 1
        if matched == min_len:
            return 1.0 if n_gold == n_pred else min_len / max_len

    # Prepare normalized dicts once in O((G + P) * K)
    prepared_pred = []
    for d in pred:
        if type(d) is not dict:
            return np.average(_align_bags(pred, gold, evaluate_pair_of_dicts))
        entry = _prepare_dict(d)
        p_len, p_vals = entry
        if p_len == 0:
            return np.average(_align_bags(pred, gold, evaluate_pair_of_dicts))
        for v in p_vals.values():
            t = type(v)
            if t not in _EVALUATOR_BY_TYPE or (t is list and len(v) == 0):
                return np.average(_align_bags(pred, gold, evaluate_pair_of_dicts))
        prepared_pred.append(entry)

    prepared_gold = []
    for d in gold:
        if type(d) is not dict:
            return np.average(_align_bags(pred, gold, evaluate_pair_of_dicts))
        entry = _prepare_dict(d)
        g_len, g_vals = entry
        if g_len == 0:
            return np.average(_align_bags(pred, gold, evaluate_pair_of_dicts))
        for v in g_vals.values():
            t = type(v)
            if t not in _EVALUATOR_BY_TYPE or (t is list and len(v) == 0):
                return np.average(_align_bags(pred, gold, evaluate_pair_of_dicts))
        prepared_gold.append(entry)

    # Build sparse key inverted index on predicted dicts; fall back to dense if dense.
    key_to_pred: Dict[Hashable, List[int]] = {}
    try:
        for p_idx, (_, p_vals) in enumerate(prepared_pred):
            for k in p_vals:
                bucket = key_to_pred.get(k)
                if bucket is None:
                    key_to_pred[k] = [p_idx]
                else:
                    bucket.append(p_idx)
    except TypeError:
        return _evaluate_prepared_dense(prepared_pred, prepared_gold)

    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n_gold)]
    prepared_pred_vals = [entry[1] for entry in prepared_pred]
    prepared_pred_lens = [entry[0] for entry in prepared_pred]
    work_budget = n_gold * n_pred
    work_done = 0

    for g_idx, (g_len, g_vals) in enumerate(prepared_gold):
        shared_sums: Dict[int, float] = {}
        for k, gv in g_vals.items():
            p_indices = key_to_pred.get(k)
            if p_indices is not None:
                work_done += len(p_indices)
                if work_done > work_budget:
                    return _evaluate_prepared_dense(prepared_pred, prepared_gold)
                for p_idx in p_indices:
                    pv = prepared_pred_vals[p_idx][k]
                    if type(pv) is type(gv):
                        s = _score_normalized_pair(pv, gv)
                        if s > 0.0:
                            shared_sums[p_idx] = shared_sums.get(p_idx, 0.0) + s
        if shared_sums:
            g_edges = adj[g_idx]
            for p_idx, s in shared_sums.items():
                f1 = calculate_f1_score(s / prepared_pred_lens[p_idx], s / g_len)
                if f1 > 0.0:
                    g_edges.append((p_idx, f1))

    total_score = _solve_linear_components(n_gold, n_pred, adj)
    return total_score / max_len
