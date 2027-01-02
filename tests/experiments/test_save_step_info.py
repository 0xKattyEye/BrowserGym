import gzip
import pickle

import numpy as np
import pytest

from browsergym.experiments.loop import ExpResult, StepInfo


def test_save_step_info_preserves_in_memory_goal_object_and_roundtrips(tmp_path):
    pixels = np.full((2, 2, 3), 64, dtype=np.uint8)
    som_pixels = np.full((2, 2, 3), 192, dtype=np.uint8)
    goal_object = (
        {"type": "text", "text": "Find the cheapest item"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    )
    obs = {
        "screenshot": pixels,
        "screenshot_som": som_pixels,
        "goal_object": goal_object,
        "url": "https://example.com",
    }
    step_info = StepInfo(step=0, obs=obs)

    step_info.save_step_info(tmp_path, save_screenshot=True, save_som=True)

    # In-memory observation must not be mutated
    assert step_info.obs["goal_object"] == goal_object
    np.testing.assert_array_equal(step_info.obs["screenshot"], pixels)
    np.testing.assert_array_equal(step_info.obs["screenshot_som"], som_pixels)

    # On-disk step pickle should still use the None placeholder + separate goal_object.pkl.gz
    with gzip.open(tmp_path / "step_0.pkl.gz", "rb") as f:
        raw_step = pickle.load(f)
    assert raw_step.obs["goal_object"] is None
    assert "screenshot" not in raw_step.obs
    assert "screenshot_som" not in raw_step.obs
    assert (tmp_path / "goal_object.pkl.gz").is_file()

    # ExpResult must transparently restore both screenshots and goal_object
    loaded = ExpResult(tmp_path).get_step_info(0)
    assert loaded.obs["goal_object"] == goal_object
    np.testing.assert_array_equal(loaded.obs["screenshot"], pixels)
    np.testing.assert_array_equal(loaded.obs["screenshot_som"], som_pixels)


def test_save_step_info_twice_keeps_goal_object_intact(tmp_path):
    goal_object = ({"type": "text", "text": "Complete checkout"},)
    step_info = StepInfo(step=0, obs={"goal_object": goal_object})

    step_info.save_step_info(tmp_path)
    assert step_info.obs["goal_object"] == goal_object

    step_info.save_step_info(tmp_path)
    assert step_info.obs["goal_object"] == goal_object

    loaded = ExpResult(tmp_path).get_step_info(0)
    assert loaded.obs["goal_object"] == goal_object


def test_save_step_info_restores_obs_when_serialization_fails(tmp_path):
    pixels = np.full((2, 2, 3), 32, dtype=np.uint8)
    som_pixels = np.full((2, 2, 3), 96, dtype=np.uint8)
    goal_object = ({"type": "text", "text": "Submit form"},)
    step_info = StepInfo(
        step=0,
        obs={
            "screenshot": pixels,
            "screenshot_som": som_pixels,
            "goal_object": goal_object,
        },
        agent_info={"unpicklable": lambda x: x},
    )

    with pytest.raises((AttributeError, pickle.PicklingError, TypeError)):
        step_info.save_step_info(tmp_path, save_screenshot=True, save_som=True)

    # All popped fields must be restored even when pickle.dump raises
    assert step_info.obs["goal_object"] == goal_object
    np.testing.assert_array_equal(step_info.obs["screenshot"], pixels)
    np.testing.assert_array_equal(step_info.obs["screenshot_som"], som_pixels)


def test_save_step_info_accepts_str_exp_dir(tmp_path):
    goal_object = ({"type": "text", "text": "Click button"},)
    step_info = StepInfo(step=0, obs={"goal_object": goal_object})

    step_info.save_step_info(str(tmp_path))

    assert step_info.obs["goal_object"] == goal_object
    loaded = ExpResult(tmp_path).get_step_info(0)
    assert loaded.obs["goal_object"] == goal_object


def test_save_step_info_empty_goal_object_not_overwritten(tmp_path):
    step_info = StepInfo(step=0, obs={"goal_object": []})

    step_info.save_step_info(tmp_path)

    assert step_info.obs["goal_object"] == []
    assert not (tmp_path / "goal_object.pkl.gz").exists()
