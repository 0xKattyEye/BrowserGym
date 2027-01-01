import os
import time

import browsergym.experiments.benchmark.utils as bench_utils
from browsergym.experiments.benchmark.utils import massage_task_within_subprocess


def _exit_without_outcome(outcome_queue, task_id: str):
    os._exit(1)


def _succeed_massage(outcome_queue, task_id: str):
    outcome_queue.put(("success", None))


def _hang_massage(outcome_queue, task_id: str):
    time.sleep(30)


def test_massage_reports_exception_when_gym_make_fails():
    outcome, err_msg = massage_task_within_subprocess(
        task_id="nonexistent.task.for.unit.test",
        timeout=10,
    )

    assert outcome == "exception"
    assert err_msg is not None
    assert "nonexistent.task.for.unit.test" in str(err_msg)


def test_massage_handles_abnormal_subprocess_exit_without_queue_empty(monkeypatch):
    monkeypatch.setattr(bench_utils, "run_massage", _exit_without_outcome)

    outcome, err_msg = massage_task_within_subprocess(
        task_id="mock.crash",
        timeout=10,
    )

    assert outcome == "exception"
    assert err_msg is not None
    assert "1" in str(err_msg)


def test_massage_success_and_timeout(monkeypatch):
    monkeypatch.setattr(bench_utils, "run_massage", _succeed_massage)
    outcome, err_msg = massage_task_within_subprocess(task_id="mock.ok", timeout=10)
    assert outcome == "success"
    assert err_msg is None

    monkeypatch.setattr(bench_utils, "run_massage", _hang_massage)
    outcome, err_msg = massage_task_within_subprocess(
        task_id="mock.hang",
        timeout=0.2,
        kill_timeout=5,
    )
    assert outcome == "timeout"
    assert "0.2" in err_msg
