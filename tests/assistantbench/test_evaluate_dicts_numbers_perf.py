"""Offline equivalence, edge-case, and algorithmic regression tests for AssistantBench
dict, number, comma, and evaluator scoring.
"""

import math
import random
import warnings

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from browsergym.assistantbench.evaluation.evaluate_utils.evaluate_dicts import (
    calc_recall,
    evaluate_dicts,
    fix_number as dict_fix_number,
)
from browsergym.assistantbench.evaluation.evaluate_utils.evaluate_numbers import (
    distance_function_log,
    evaluate_numbers,
)
from browsergym.assistantbench.evaluation.evaluate_utils.utils import _align_bags, _fix_comma
from browsergym.assistantbench.evaluation.evaluator import (
    find_isnan,
    fix_ans,
    fix_number as eval_fix_number,
    parse_answer,
    question_scorer,
)


def _reference_align_bags(predicted, gold, method):
    scores = np.zeros([len(gold), len(predicted)])
    for gi, g_item in enumerate(gold):
        for pi, p_item in enumerate(predicted):
            scores[gi, pi] = method(p_item, g_item)
    row_ind, col_ind = linear_sum_assignment(-scores)
    max_scores = np.zeros([max(len(gold), len(predicted))])
    for row, col in zip(row_ind, col_ind):
        max_scores[row] = max(max_scores[row], scores[row, col])
    return max_scores


def _reference_evaluate_dicts(pred, gold):
    if not (type(pred) == dict or len(pred) == 0 or (type(pred) == list and type(pred[0]) == dict)):
        return 0
    max_alignment_scores = _reference_align_bags(
        pred, gold, evaluate_dicts.__globals__["evaluate_pair_of_dicts"]
    )
    return np.average(max_alignment_scores)


def _assert_close(a, b, tol=1e-12):
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        if math.isnan(a) and math.isnan(b):
            return
        assert math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tol)
    else:
        assert a == b


class TestFixCommaEquivalence:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("3080000", "3080000"),
            ("", ""),
            ("hello", "hello"),
            ("3,080,000", "3080000"),
            ("1,010,000", "1010000"),
            ("12,34,567", "1234567"),
            ("1,2,3", "1,2,3"),
            ("1,000", "1000"),
            ("1,234", "1234"),
            ("-1,000", "-1000"),
            ("1,000.50", "1000.50"),
            ("1,234.56", "1234.56"),
            ("14,2", "14.2"),
            ("3,14", "3.14"),
            ("0,125", "0.125"),
            ("-0,125", "-0.125"),
            ("00,125", "00125"),
            ("1,0000", "1,0000"),
            ("1,000.", "1,000."),
            ("1,000\n", "1,000\n"),
            ("1,000.5\n", "1,000.5\n"),
            (",123", ",123"),
            ("-,123", "-,123"),
            ("1,", "1,"),
            ("1,.5", "1,.5"),
            ("٣,٠٨٠", "٣٠٨٠"),
            ("٣,١٢", "٣.١٢"),
            ("²,³", "²,³"),
        ],
    )
    def test_fix_comma_cases(self, raw, expected):
        assert _fix_comma(raw) == expected


class TestDistanceFunctionLogEquivalence:
    @pytest.mark.parametrize(
        "pred, gold, expected",
        [
            (0.0, 0.0, 1),
            (-0.0, 0.0, 1),
            (10.0, 10.0, 1),
            (-10.0, -10.0, 1),
            (0.0, 1e-4, 1),
            (1e-4, 0.0, 1),
            (10.0, 20.0, 1.0 - math.log(2.0)),
            (20.0, 10.0, 1.0 - math.log(2.0)),
            (-10.0, -20.0, 1.0 - math.log(2.0)),
            (10.0, 100.0, 0.0),
            (100.0, 10.0, 0.0),
            (5.0, -5.0, 0),
            (-5.0, 5.0, 0),
            (0.0, -5.0, 0),
            (-5.0, 0.0, 0),
            (float("inf"), 10.0, 0),
            (float("-inf"), 10.0, 0),
            (float("nan"), 10.0, 0),
            (float("nan"), float("nan"), 0),
            (float("inf"), float("inf"), 0),
        ],
    )
    def test_distance_function_log_values(self, pred, gold, expected):
        _assert_close(distance_function_log(pred, gold), expected)

    def test_extreme_ratio_matches_numpy(self):
        assert distance_function_log(1e-300, 1e300) == 0.0
        assert distance_function_log(1e308, 1e-308) == 0.0

    def test_evaluate_numbers_strings(self):
        assert evaluate_numbers("42", "42") == 1
        assert evaluate_numbers("bad", "42") == 0
        assert evaluate_numbers("42", "bad") == 0


class TestAlignBagsEquivalence:
    def test_empty_and_1d_paths(self):
        def method(p, g):
            return 1.0 - abs(p - g) / 10.0

        for g_len in (0, 1, 2, 5):
            for p_len in (0, 1, 2, 5):
                gold = list(range(g_len))
                pred = list(range(p_len))
                got = _align_bags(pred, gold, method)
                exp = _reference_align_bags(pred, gold, method)
                assert np.allclose(got, exp)

    def test_nan_propagates_value_error(self):
        for g_len, p_len in ((1, 1), (1, 3), (3, 1), (2, 2)):
            gold = [0] * g_len
            pred = [0] * p_len
            with pytest.raises(ValueError):
                _align_bags(pred, gold, lambda p, g: float("nan"))

    def test_negative_scores_clamped_to_zero(self):
        got = _align_bags([0, 1], [0], lambda p, g: -1.0)
        exp = _reference_align_bags([0, 1], [0], lambda p, g: -1.0)
        assert np.allclose(got, exp)


class TestFixNumberAndEvaluatorEdgeCases:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("\x1c42", 42.0),
            ("\x1d42", 42.0),
            ("\x1e42", 42.0),
            ("\x1f42", 42.0),
            (" $1,000 ", 1000.0),
            ("25%", 25.0),
            ("100sqft", 100.0),
        ],
    )
    def test_control_separator_and_units_fix_number(self, raw, expected):
        assert dict_fix_number(raw) == expected
        assert eval_fix_number(raw) == (expected, True)

    def test_find_isnan_types(self):
        assert find_isnan(float("nan")) is True
        assert find_isnan(np.float64("nan")) is True
        assert find_isnan(1.5) is False
        assert find_isnan("nan") is False
        assert find_isnan(None) is False
        assert find_isnan([1, 2]) is False
        assert find_isnan(np.array([1.0, 2.0])) is False

    def test_fix_ans_and_parse_answer(self):
        assert fix_ans("plain text") == "plain text"
        assert fix_ans(123) == 123
        assert fix_ans("{'a': '1', 'b': '2'}") == '{"a": "1", "b": "2"}'
        assert parse_answer(["{'a': 1}"]) == ([{"a": 1}], "json")
        assert parse_answer(["hello"]) == ("hello", "string")
        assert parse_answer(["3,080,000"]) == (3080000.0, "number")

    def test_question_scorer_numeric_and_json(self):
        assert question_scorer("The answer is 3,080,000", "3080000") == (0.0, 1.0)
        assert question_scorer("3,080,000", "3080000") == (1.0, 1.0)
        assert question_scorer(
            '{"sender": "DHL", "price": "1,000"}', '{"sender": "DHL", "price": 1000}'
        ) == (1.0, 1.0)
        assert question_scorer(
            '{"sender": "DHL", "price": "1,000"}', "{'sender': 'DHL', 'price': 1000}"
        ) == (1.0, 1.0)


class TestEvaluateDictsEquivalence:
    def test_bool_does_not_match_float_or_int(self):
        gold = [{"flag": True, "other": 1.0}, {"flag": False, "other": 2.0}]
        pred = [{"flag": 1.0, "other": True}, {"flag": 0.0, "other": 2.0}]
        _assert_close(evaluate_dicts(pred, gold), _reference_evaluate_dicts(pred, gold))

    def test_empty_list_value_preserves_value_error(self):
        gold = [{"a": []}]
        pred = [{"a": []}]
        with pytest.raises(ValueError):
            evaluate_dicts(pred, gold)

    def test_unsupported_matching_type_preserves_key_error(self):
        gold = [{"a": None}, {"a": "ok"}]
        pred = [{"a": None}, {"a": "ok"}]
        with pytest.raises(KeyError):
            evaluate_dicts(pred, gold)

    def test_non_greedy_hungarian_2x2_and_3x3(self):
        gold2 = [{"k1": 100, "k2": 10}, {"k1": 100, "k2": 3}]
        pred2 = [{"k1": 100, "k2": 3}, {"k1": 100, "k2": 4}]
        _assert_close(evaluate_dicts(pred2, gold2), _reference_evaluate_dicts(pred2, gold2))

        gold3 = [{"a": 10, "b": 10, "c": 10}, {"a": 10, "b": 5, "c": 5}, {"a": 10, "b": 5, "c": 1}]
        pred3 = [{"a": 10, "b": 5, "c": 5}, {"a": 10, "b": 5, "c": 1}, {"a": 10, "b": 10, "c": 10}]
        _assert_close(evaluate_dicts(pred3, gold3), _reference_evaluate_dicts(pred3, gold3))

    def test_empty_and_unbalanced_lists(self):
        gold = [{"a": 1}, {"b": 2}]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            assert math.isnan(evaluate_dicts([], []))
            assert evaluate_dicts([], gold) == 0.0
            assert evaluate_dicts(gold, []) == 0.0

    def test_non_list_pred_returns_zero(self):
        assert evaluate_dicts("not a list", [{"a": 1}]) == 0

    def test_randomized_differential_equivalence(self):
        rng = random.Random(1337)
        keys = [f"k{i}" for i in range(8)]
        vals = [
            "DHL",
            "FedEx",
            "UPS",
            "New York",
            0,
            1,
            10,
            100,
            "1,000",
            "14,2",
            "$55",
            True,
            False,
            float("nan"),
            float("inf"),
            ["x", "y"],
            [],
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for _ in range(150):
                g_len = rng.choice([0, 1, 2, 3, 5, 8])
                p_len = rng.choice([0, 1, 2, 3, 5, 8])
                gold = [
                    {k: rng.choice(vals) for k in rng.sample(keys, rng.randint(0, len(keys)))}
                    for _ in range(g_len)
                ]
                pred = [
                    {k: rng.choice(vals) for k in rng.sample(keys, rng.randint(0, len(keys)))}
                    for _ in range(p_len)
                ]
                err_got = err_exp = None
                try:
                    got = evaluate_dicts(pred, gold)
                except Exception as exc:
                    err_got = type(exc)
                try:
                    exp = _reference_evaluate_dicts(pred, gold)
                except Exception as exc:
                    err_exp = type(exc)
                assert err_got == err_exp
                if err_got is None:
                    _assert_close(got, exp)

    def test_calc_recall_direct(self):
        gold = {"a": "1,000", "b": "DHL", "c": 10}
        pred = {"a": 1000, "b": "DHL", "c": 10.0}
        _assert_close(calc_recall(pred, gold, True), 1.0)
        _assert_close(calc_recall(gold, pred, False), 1.0)
        _assert_close(calc_recall({}, gold, True), 0.0)
        assert math.isnan(calc_recall(gold, {}, True))
