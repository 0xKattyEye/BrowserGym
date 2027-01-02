import dataclasses
import io
import logging

import pytest

from browsergym.experiments.loop import AbstractAgentArgs, EnvArgs, ExpArgs


@dataclasses.dataclass
class _DummyAgentArgs(AbstractAgentArgs):
    def make_agent(self):
        raise NotImplementedError


def _make_exp_args(exp_dir):
    return ExpArgs(
        agent_args=_DummyAgentArgs(),
        env_args=EnvArgs(task_name="miniwob.click-test", task_seed=42),
        exp_dir=exp_dir,
    )


def test_set_logger_removes_all_adjacent_stream_handlers(tmp_path):
    root_logger = logging.getLogger()
    orig_handlers = list(root_logger.handlers)
    orig_level = root_logger.level

    stream_1 = logging.StreamHandler(io.StringIO())
    stream_2 = logging.StreamHandler(io.StringIO())
    stream_3 = logging.StreamHandler(io.StringIO())
    non_stream = logging.NullHandler()

    root_logger.handlers = [stream_1, stream_2, stream_3, non_stream]

    exp_args = _make_exp_args(tmp_path)
    try:
        exp_args._set_logger()
        assert stream_1 not in root_logger.handlers
        assert stream_2 not in root_logger.handlers
        assert stream_3 not in root_logger.handlers
        assert non_stream in root_logger.handlers
        assert exp_args.logging_file_handler in root_logger.handlers
    finally:
        for h in list(root_logger.handlers):
            if h not in orig_handlers and isinstance(h, logging.FileHandler):
                root_logger.removeHandler(h)
                h.close()
        root_logger.handlers = orig_handlers
        root_logger.setLevel(orig_level)


def test_set_logger_removes_adjacent_file_handlers(tmp_path):
    root_logger = logging.getLogger()
    orig_handlers = list(root_logger.handlers)
    orig_level = root_logger.level

    stale_file_1 = logging.FileHandler(tmp_path / "stale_1.log")
    stale_file_2 = logging.FileHandler(tmp_path / "stale_2.log")
    root_logger.handlers = [stale_file_1, stale_file_2]

    exp_args = _make_exp_args(tmp_path)
    try:
        exp_args._set_logger()
        assert stale_file_1 not in root_logger.handlers
        assert stale_file_2 not in root_logger.handlers
    finally:
        for h in list(root_logger.handlers):
            if h not in orig_handlers and isinstance(h, logging.FileHandler):
                root_logger.removeHandler(h)
                h.close()
        for stale in (stale_file_1, stale_file_2):
            if stale in root_logger.handlers:
                root_logger.removeHandler(stale)
            stale.close()
        root_logger.handlers = orig_handlers
        root_logger.setLevel(orig_level)


def test_set_and_unset_logger_repeated_cycles_do_not_duplicate_stream_handlers(tmp_path):
    root_logger = logging.getLogger()
    orig_handlers = list(root_logger.handlers)
    orig_level = root_logger.level

    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    dir_a.mkdir()
    dir_b.mkdir()

    # Simulate a pre-existing console StreamHandler alongside a non-stream handler
    root_logger.handlers = [logging.StreamHandler(io.StringIO()), logging.NullHandler()]

    try:
        exp_a = _make_exp_args(dir_a)
        exp_a._set_logger()
        exp_a._unset_logger()

        exp_b = _make_exp_args(dir_b)
        exp_b._set_logger()
        exp_b._unset_logger()

        stream_handlers = [
            h
            for h in root_logger.handlers
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        ]
        assert len(stream_handlers) == 1
    finally:
        for h in list(root_logger.handlers):
            if h not in orig_handlers and isinstance(h, logging.FileHandler):
                root_logger.removeHandler(h)
                h.close()
        root_logger.handlers = orig_handlers
        root_logger.setLevel(orig_level)


def test_unset_logger_safe_when_set_logger_failed(tmp_path):
    missing_dir = tmp_path / "does_not_exist"
    exp_args = _make_exp_args(missing_dir)

    with pytest.raises(FileNotFoundError):
        exp_args._set_logger()

    # Calling _unset_logger() in a finally block after _set_logger() fails must not raise AttributeError
    exp_args._unset_logger()
