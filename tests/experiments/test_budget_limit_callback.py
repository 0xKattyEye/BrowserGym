import logging
from unittest.mock import MagicMock

from browsergym.experiments.callbacks import BudgetLimitCallback


def _make_step_info(tokens: int, step: int = 0):
    si = MagicMock()
    si.step = step
    si.stats = {"n_token_agent_messages": tokens}
    return si


def test_no_false_warning_at_zero_tokens_when_threshold_truncates_to_zero(caplog):
    cb = BudgetLimitCallback(max_tokens=10, warn_at_pct=0.05)
    cb.on_exp_start(MagicMock())

    with caplog.at_level(logging.WARNING, logger="browsergym.experiments.callbacks"):
        cb.on_step_end(_make_step_info(tokens=0, step=0), is_done=False)
        assert caplog.records == []

        cb.on_step_end(_make_step_info(tokens=1, step=1), is_done=False)

    assert len(caplog.records) == 1
    assert "reached 10% of budget 10." in caplog.records[0].message


def test_no_premature_warning_from_float_truncation(caplog):
    cb = BudgetLimitCallback(max_tokens=100, warn_at_pct=0.29)
    cb.on_exp_start(MagicMock())

    with caplog.at_level(logging.WARNING, logger="browsergym.experiments.callbacks"):
        # 28% is strictly below 29% and must not warn (int(100 * 0.29) was 28 due to float error)
        cb.on_step_end(_make_step_info(tokens=28, step=0), is_done=False)
        assert caplog.records == []

        # 29% reaches warn_at_pct=0.29 and should report 29% (not 28% from int(29/100*100))
        cb.on_step_end(_make_step_info(tokens=1, step=1), is_done=False)

    assert len(caplog.records) == 1
    assert "29%" in caplog.records[0].message


def test_no_premature_warning_from_integer_truncation(caplog):
    cb = BudgetLimitCallback(max_tokens=5, warn_at_pct=0.5)
    cb.on_exp_start(MagicMock())

    with caplog.at_level(logging.WARNING, logger="browsergym.experiments.callbacks"):
        # 2/5 = 40% < 50% must not warn
        cb.on_step_end(_make_step_info(tokens=2, step=0), is_done=False)
        assert caplog.records == []

        # 3/5 = 60% >= 50% should warn and report 60%
        cb.on_step_end(_make_step_info(tokens=1, step=1), is_done=False)

    assert len(caplog.records) == 1
    assert "60%" in caplog.records[0].message


def test_warning_logs_actual_usage_percentage(caplog):
    cb = BudgetLimitCallback(max_tokens=1000, warn_at_pct=0.8)
    cb.on_exp_start(MagicMock())

    with caplog.at_level(logging.WARNING, logger="browsergym.experiments.callbacks"):
        cb.on_step_end(_make_step_info(tokens=950, step=0), is_done=False)

    assert len(caplog.records) == 1
    assert "95%" in caplog.records[0].message
