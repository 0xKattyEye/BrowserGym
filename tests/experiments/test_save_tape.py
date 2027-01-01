import dataclasses
import gzip
import json
import pickle
from pathlib import Path
from unittest.mock import PropertyMock, patch

import numpy as np
import pytest

from browsergym.experiments.loop import (
    AbstractAgentArgs,
    DataclassJSONEncoder,
    EnvArgs,
    ExpArgs,
    ExpResult,
    StepInfo,
)


@dataclasses.dataclass
class _DummyAgentArgs(AbstractAgentArgs):
    agent_name: str = "dummy_agent"

    def make_agent(self):
        raise NotImplementedError


def _write_minimal_experiment(exp_dir: Path, storage_state: Path | None = None) -> Path:
    exp_dir.mkdir(parents=True, exist_ok=True)
    env_args = EnvArgs(
        task_name="miniwob.click-test",
        task_seed=42,
        storage_state=storage_state,
    )
    exp_args = ExpArgs(
        agent_args=_DummyAgentArgs(),
        env_args=env_args,
        exp_dir=str(exp_dir),
        exp_id="test-exp-id",
    )
    with open(exp_dir / "exp_args.pkl", "wb") as f:
        pickle.dump(exp_args, f)

    step_info = StepInfo(
        step=0,
        obs={"url": "http://example.com", "goal": "Click the button"},
        reward=1.0,
        raw_reward=1.0,
        terminated=True,
        truncated=False,
        action='click("1")',
        agent_info={"think": "Click button 1", "extra_info": {}},
        stats={"step_elapsed": 0.1, "agent_elapsed": 0.2},
    )
    with gzip.open(exp_dir / "step_0.pkl.gz", "wb") as f:
        pickle.dump(step_info, f)

    with open(exp_dir / "summary_info.json", "w") as f:
        json.dump({"n_steps": 1, "cum_reward": 1.0, "terminated": True, "truncated": False}, f)

    return exp_dir


def test_save_tape_serializes_path_objects(tmp_path):
    exp_dir = _write_minimal_experiment(
        tmp_path / "exp_run",
        storage_state=tmp_path / "storage_state.json",
    )

    result = ExpResult(exp_dir)
    result.save_tape()

    tape_path = exp_dir / "tape.json"
    assert tape_path.exists()

    tape = json.loads(tape_path.read_text(encoding="utf-8"))
    assert isinstance(tape["metadata"]["result"]["exp_dir"], str)
    assert tape["metadata"]["result"]["exp_dir"] == str(exp_dir)
    assert tape["metadata"]["result"]["env_args.storage_state"] == str(
        tmp_path / "storage_state.json"
    )
    assert len(tape["steps"]) == 3


def test_save_tape_raises_if_file_already_exists(tmp_path):
    exp_dir = _write_minimal_experiment(tmp_path / "exp_dup")

    result = ExpResult(exp_dir)
    result.save_tape()

    with pytest.raises(FileExistsError):
        result.save_tape()


def test_save_tape_does_not_leave_empty_file_on_serialization_error(tmp_path):
    exp_dir = _write_minimal_experiment(tmp_path / "exp_err")
    result = ExpResult(exp_dir)

    with patch.object(ExpResult, "tape", new_callable=PropertyMock) as mock_tape:
        mock_tape.return_value = {"steps": [], "metadata": {"bad": object()}}
        with pytest.raises(TypeError):
            result.save_tape()

    assert not (exp_dir / "tape.json").exists()


def test_dataclass_json_encoder_serializes_path():
    payload = {
        "path": Path("/tmp/example"),
        "flag": np.bool_(True),
        "count": np.int64(3),
        "score": np.float64(0.5),
    }
    decoded = json.loads(json.dumps(payload, cls=DataclassJSONEncoder))
    assert decoded == {
        "path": "/tmp/example",
        "flag": True,
        "count": 3,
        "score": 0.5,
    }
