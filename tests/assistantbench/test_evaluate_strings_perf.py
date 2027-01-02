import math

import numpy as np
import pytest

from browsergym.assistantbench.evaluation.evaluate_utils import evaluate_strings as es


def _reference_align_mean(predicted_bags, gold_bags) -> float:
    """Reference O(G * P) alignment using the original dense definition."""
    num_gold = len(gold_bags)
    num_pred = len(predicted_bags)
    if num_gold == 0 or num_pred == 0:
        return float(np.mean(np.zeros(max(num_gold, num_pred))))
    scores = np.zeros((num_gold, num_pred))
    for g_idx, g_bag in enumerate(gold_bags):
        for p_idx, p_bag in enumerate(predicted_bags):
            g_nums = {w for w in g_bag if es._is_number(w)}
            p_nums = {w for w in p_bag if es._is_number(w)}
            if (not g_nums) or g_nums.intersection(p_nums):
                scores[g_idx, p_idx] = es._compute_f1(p_bag, g_bag)
    row_ind, col_ind = es.linear_sum_assignment(-scores)
    max_scores = np.zeros(max(num_gold, num_pred))
    for row, col in zip(row_ind, col_ind):
        max_scores[row] = max(max_scores[row], scores[row, col])
    return float(np.mean(max_scores))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "---",
        "the a an",
        "The quick brown fox jumps over 123 lazy dogs.",
        "Price is $45,000 or 3,080,000 sqft on 2027-01-02 (+3.5, -50.2, .5, 5.)",
        "$5.00 (+3.5, -50.2, .5, 5.) 99.5 100%",
        "a\tthe\nline2\r\n",
        "the\u00a0cat a\u00a0book an\u00a0apple",
        "a\x1fb the\x1fc",
        "the—fox a—dog",
        "can't won't (the) 'a' \"an\"",
        "inf infinity nan -inf +inf 1e5 2.5E-2 1_000",
        "Café αβγ ٣",
        "a. b, c! d? e: f; g/h",
    ],
)
def test_normalize_answer_equivalence(text: str):
    # Exact reference pipeline from upstream _normalize_answer
    def ref_norm(s: str) -> str:
        parts = []
        for tok in es._tokenize(s):
            t = es._white_space_fix(
                es._remove_articles(es._normalize_number(es._remove_punc(es._lower(tok))))
            )
            if t.strip():
                parts.append(t)
        return " ".join(parts).strip()

    assert es._normalize_answer(text) == ref_norm(text)


def test_helper_functions_equivalence():
    for s in [
        "",
        "42",
        "-3.5",
        "+3.5",
        ".5",
        "5.",
        "1e5",
        "inf",
        "infinity",
        "nan",
        "1_000",
        "٣",
        "hello",
        "info",
        "in",
    ]:
        try:
            float(s)
            expected = True
        except ValueError:
            expected = False
        assert es._is_number(s) is expected

    assert es._remove_punc("3.14") == "3.14"
    assert es._remove_punc("hello, world!") == "hello world"
    assert es._tokenize("a-b  c--d") == ["a", "b", "", "c", "", "d"]


@pytest.mark.parametrize(
    "pred,gold",
    [
        # Single-element vs multi-element (G=1 and P=1 fast paths)
        ("alpha 10 beta", ["alpha 10 beta", "gamma 20 delta", "epsilon"]),
        (["alpha 10 beta", "gamma 20 delta", "epsilon"], "alpha 10 beta"),
        ("the cat", ["dog", "bird", "fish"]),
        # Empty bags (empty vs empty == 1.0, empty vs non-empty == 0.0)
        (["", "the", "a"], ["", "---", "an"]),
        (["", "alpha"], ["", "beta", "gamma"]),
        (["alpha", "beta", ""], ["", "alpha"]),
        # Both G > 1 and P > 1 with G < P, G == P, G > P
        (
            ["order 100 alpha", "order 101 beta", "order 102 gamma"],
            ["order 100 alpha", "order 101 beta", "order 102 gamma"],
        ),
        (
            ["order 100 alpha", "order 101 beta"],
            ["order 100 alpha extra", "order 101 beta extra", "order 102 gamma extra"],
        ),
        (
            ["order 100 alpha extra", "order 101 beta extra", "order 102 gamma extra"],
            ["order 100 alpha", "order 101 beta"],
        ),
        # 2x2 connected components with conflicting preferences (Hungarian non-greedy)
        (
            ["a b c", "a b d"],
            ["a b c x", "a b c"],
        ),
        # Multiple empty gold bags sharing one empty pred bag (cp_len == 1 with cg_len > 1)
        (
            ["", "", "alpha 1"],
            ["", "beta 1", "gamma 2"],
        ),
        # Multiple empty pred bags sharing one empty gold bag (cg_len == 1 with cp_len > 1)
        (
            ["", "beta 1", "gamma 2"],
            ["", "", "alpha 1"],
        ),
        # Non-string coercion
        (123, "123"),
        (45.5, ["45.5", "67.25"]),
    ],
)
def test_evaluate_strings_and_get_metrics_equivalence(pred, gold):
    p_in = pred if isinstance(pred, (list, str)) else str(pred)
    g_in = gold if isinstance(gold, (list, str)) else str(gold)
    _, p_bags = es._answer_to_bags(p_in)
    _, g_bags = es._answer_to_bags(g_in)
    expected_f1 = _reference_align_mean(p_bags, g_bags)

    actual_f1 = es.evaluate_strings(pred, gold)
    assert math.isclose(actual_f1, expected_f1, rel_tol=1e-12, abs_tol=1e-12)

    actual_em, actual_rounded_f1 = es.get_metrics(p_in, g_in)
    assert actual_rounded_f1 == round(expected_f1, 2)
    assert actual_em in (0.0, 1.0)


def test_large_sparse_exact_fuzzy_and_dense_equivalence():
    # 1. Exact match with G < P and P < G (tests both sides of optimality certificate)
    gold_60 = [f"item {i} price {100 + i}" for i in range(60)]
    pred_90 = [f"item {i} price {100 + i}" for i in range(90)]
    assert es.evaluate_strings(pred_90, gold_60) == pytest.approx(60.0 / 90.0)
    assert es.evaluate_strings(gold_60, pred_90) == pytest.approx(60.0 / 90.0)

    # 2. Fuzzy numbered list with non-trivial connected components (> 4x4)
    gold_80 = [f"order {1000 + i % 10} item_{i} cat_{i % 4}" for i in range(80)]
    pred_80 = [f"order {1000 + i % 10} item_{i} cat_{i % 4} fast" for i in range(80)]
    _, pb = es._answer_to_bags(pred_80)
    _, gb = es._answer_to_bags(gold_80)
    assert math.isclose(
        es.evaluate_strings(pred_80, gold_80),
        _reference_align_mean(pb, gb),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    # 3. Zero-exact-match sparse list (no numbers, disjoint tokens except matching pairs)
    gold_sp = [f"region{i} district{i * 2} sector{i * 3}" for i in range(70)]
    pred_sp = [f"region{i} district{i * 2} extra{i}" for i in range(70)]
    _, pb = es._answer_to_bags(pred_sp)
    _, gb = es._answer_to_bags(gold_sp)
    assert math.isclose(
        es.evaluate_strings(pred_sp, gold_sp),
        _reference_align_mean(pb, gb),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    # 4. Dense fallback path (trigger total_postings > 32 * (G + P))
    dense_toks = [f"tok{k}" for k in range(70)]
    gold_d = [" ".join(dense_toks + [f"u{i}"]) for i in range(40)]
    pred_d = [" ".join(dense_toks + [f"v{i}"]) for i in range(40)]
    _, pb = es._answer_to_bags(pred_d)
    _, gb = es._answer_to_bags(gold_d)
    assert math.isclose(
        es.evaluate_strings(pred_d, gold_d),
        _reference_align_mean(pb, gb),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_empty_list_behavior_matches_numpy_mean():
    assert math.isnan(es.evaluate_strings([], []))
    assert es.evaluate_strings([], ["a", "b"]) == 0.0
    assert es.evaluate_strings(["a", "b"], []) == 0.0
    em, f1 = es.get_metrics([], [])
    assert em == 1.0 and math.isnan(f1)
