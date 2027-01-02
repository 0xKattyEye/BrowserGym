import importlib.resources
import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import browsergym.webarena.task as wa_task
from browsergym.webarena.task import GenericWebArenaTask
from browsergym.webarenalite.task import WebArenaLiteTask


def _make_fake_webarena_instance():
    inst = MagicMock()
    inst.urls = {
        "reddit": "http://reddit.test",
        "gitlab": "http://gitlab.test",
        "shopping": "http://shopping.test",
        "shopping_admin": "http://shopping-admin.test",
        "wikipedia": "http://wikipedia.test",
        "map": "http://map.test",
        "classifieds": "http://classifieds.test",
    }
    inst.home_url = "http://home.test"
    inst.classifieds_reset_token = "token"
    inst.credentials = {}
    return inst


def _install_resource_module(monkeypatch, module_name: str, rel_path: str, payload):
    pkg = types.ModuleType(module_name)
    pkg.__path__ = []
    data = json.dumps(payload)

    class _FakeResource:
        def read_text(self, encoding="utf-8"):
            return data

    class _FakeFiles:
        def joinpath(self, path):
            assert path == rel_path
            return _FakeResource()

    orig_files = importlib.resources.files
    monkeypatch.setattr(
        importlib.resources,
        "files",
        lambda package: _FakeFiles() if package in (module_name, pkg) else orig_files(package),
    )
    monkeypatch.setitem(sys.modules, module_name, pkg)


def _load_task_module_from_repo(monkeypatch, package_name: str, module_name: str, rel_file: str):
    repo_root = Path(__file__).resolve().parents[2]
    task_path = repo_root / rel_file

    if package_name not in sys.modules:
        pkg = types.ModuleType(package_name)
        pkg.__path__ = [str(task_path.parent)]
        monkeypatch.setitem(sys.modules, package_name, pkg)

    spec = importlib.util.spec_from_file_location(module_name, task_path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, mod)
    spec.loader.exec_module(mod)
    return mod


def test_webarena_missing_task_id_reports_requested_task_id(monkeypatch):
    monkeypatch.setattr(wa_task, "WebArenaInstance", _make_fake_webarena_instance)
    _install_resource_module(
        monkeypatch,
        "webarena",
        "test.raw.json",
        [{"task_id": 1, "intent_template_id": 10, "intent": "demo"}],
    )

    task = GenericWebArenaTask(seed=0, task_id=1)
    assert len(task.task_configs) == 1

    with pytest.raises(ValueError, match=r"Could not find any task config with task_id=99999\."):
        GenericWebArenaTask(seed=0, task_id=99999)

    with pytest.raises(
        ValueError, match=r"Could not find any task config with intent_template_id=99999\."
    ):
        GenericWebArenaTask(seed=0, intent_template_id=99999)

    with pytest.raises(ValueError, match=r"One and only one"):
        GenericWebArenaTask(seed=0, task_id=1, intent_template_id=10)


def test_webarenalite_missing_task_id_reports_old_task_id(monkeypatch):
    monkeypatch.setattr(wa_task, "WebArenaInstance", _make_fake_webarena_instance)
    _install_resource_module(
        monkeypatch,
        "webarena",
        "test.raw.json",
        [{"task_id": 1, "intent_template_id": 10, "intent": "from parent dataset"}],
    )
    _install_resource_module(
        monkeypatch,
        "browsergym.webarenalite",
        "test_webarena_lite.raw.json",
        [{"task_id": 0, "old_task_id": 42, "intent_template_id": 7, "intent": "lite task"}],
    )

    task = WebArenaLiteTask(seed=0, task_id=42)
    assert len(task.task_configs) == 1
    assert task.task_configs[0]["old_task_id"] == 42

    with pytest.raises(
        ValueError, match=r"Could not find any task config with old_task_id=99999\."
    ):
        WebArenaLiteTask(seed=0, task_id=99999)


def test_visualwebarena_missing_task_id_reports_requested_task_id(monkeypatch):
    if "torch" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))

    vwa_pkg = types.ModuleType("browsergym.visualwebarena")
    vwa_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "browsergym.visualwebarena", vwa_pkg)

    inst_mod = types.ModuleType("browsergym.visualwebarena.instance")
    inst_mod.VisualWebArenaInstance = _make_fake_webarena_instance
    monkeypatch.setitem(sys.modules, "browsergym.visualwebarena.instance", inst_mod)

    utils_mod = types.ModuleType("browsergym.visualwebarena.utils")
    utils_mod.image_url_to_pil_image = lambda url: None
    utils_mod.pil_image_to_data_uri = lambda img: ""
    monkeypatch.setitem(sys.modules, "browsergym.visualwebarena.utils", utils_mod)

    _install_resource_module(
        monkeypatch,
        "visualwebarena",
        "test_raw.json",
        [{"task_id": 5, "intent_template_id": 20, "intent": "visual demo"}],
    )

    vwa_mod = _load_task_module_from_repo(
        monkeypatch,
        "browsergym.visualwebarena",
        "browsergym.visualwebarena.task",
        "browsergym/visualwebarena/src/browsergym/visualwebarena/task.py",
    )

    task = vwa_mod.GenericVisualWebArenaTask(seed=0, task_id=5)
    assert len(task.task_configs) == 1

    with pytest.raises(ValueError, match=r"Could not find any task config with task_id=88888\."):
        vwa_mod.GenericVisualWebArenaTask(seed=0, task_id=88888)


def test_webarena_verified_missing_task_id_reports_requested_task_id(monkeypatch):
    monkeypatch.setattr(wa_task, "WebArenaInstance", _make_fake_webarena_instance)
    _install_resource_module(
        monkeypatch,
        "webarena",
        "test.raw.json",
        [{"task_id": 1, "intent_template_id": 10, "intent": "from parent dataset"}],
    )
    _install_resource_module(
        monkeypatch,
        "webarena_verified",
        "assets/dataset/webarena-verified.json",
        [{"task_id": 77, "intent_template_id": 30, "intent": "verified task"}],
    )

    wav_bg_pkg = types.ModuleType("browsergym.webarena_verified")
    wav_bg_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "browsergym.webarena_verified", wav_bg_pkg)

    eval_mod = types.ModuleType("browsergym.webarena_verified.evaluators")
    eval_mod.WebArenaVerifiedEvaluator = MagicMock
    monkeypatch.setitem(sys.modules, "browsergym.webarena_verified.evaluators", eval_mod)

    wav_pkg = types.ModuleType("webarena_verified")
    wav_pkg.__path__ = []
    wav_api = types.ModuleType("webarena_verified.api")
    wav_api.WebArenaVerifiedDataReader = MagicMock
    wav_api.WebArenaVerifiedEvaluator = MagicMock
    wav_types = types.ModuleType("webarena_verified.types")
    wav_types.FinalAgentResponse = MagicMock()
    wav_types.WebArenaVerifiedTask = MagicMock
    wav_types_config = types.ModuleType("webarena_verified.types.config")
    wav_types_config.EnvironmentConfig = MagicMock
    wav_types_config.WebArenaSite = MagicMock
    wav_types_config.WebArenaVerifiedConfig = MagicMock
    wav_types_eval = types.ModuleType("webarena_verified.types.eval")
    wav_types_eval.TaskEvalContext = MagicMock
    wav_types_eval.TaskEvalResult = MagicMock
    wav_types_tracing = types.ModuleType("webarena_verified.types.tracing")
    wav_types_tracing.NetworkTrace = MagicMock

    for name, mod_obj in [
        ("webarena_verified", wav_pkg),
        ("webarena_verified.api", wav_api),
        ("webarena_verified.types", wav_types),
        ("webarena_verified.types.config", wav_types_config),
        ("webarena_verified.types.eval", wav_types_eval),
        ("webarena_verified.types.tracing", wav_types_tracing),
    ]:
        monkeypatch.setitem(sys.modules, name, mod_obj)

    wav_mod = _load_task_module_from_repo(
        monkeypatch,
        "browsergym.webarena_verified",
        "browsergym.webarena_verified.task",
        "browsergym/webarena_verified/src/browsergym/webarena_verified/task.py",
    )

    task = wav_mod.WebArenaVerifiedTask(seed=0, task_id=77)
    assert len(task.task_configs) == 1
    assert task.task_configs[0]["task_id"] == 77

    with pytest.raises(ValueError, match=r"Could not find any task config with task_id=77777\."):
        wav_mod.WebArenaVerifiedTask(seed=0, task_id=77777)
