import builtins

from browsergym.experiments.loop import _get_env_name

_OPTIONAL_WEBARENA_PACKAGES = {
    "browsergym.webarena",
    "browsergym.webarenalite",
    "browsergym.webarena_verified",
}


def _import_with_installed(monkeypatch, installed: set[str]) -> set[str]:
    real_import = builtins.__import__
    imported: set[str] = set()

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in _OPTIONAL_WEBARENA_PACKAGES:
            imported.add(name)
            if name not in installed:
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    return imported


def test_get_env_name_webarena_imports_only_webarena(monkeypatch):
    imported = _import_with_installed(monkeypatch, {"browsergym.webarena"})

    assert _get_env_name("webarena.410") == "browsergym/webarena.410"
    assert imported == {"browsergym.webarena"}


def test_get_env_name_webarenalite_imports_only_webarenalite(monkeypatch):
    imported = _import_with_installed(monkeypatch, {"browsergym.webarenalite"})

    assert _get_env_name("webarenalite.0") == "browsergym/webarenalite.0"
    assert imported == {"browsergym.webarenalite"}


def test_get_env_name_webarena_verified_imports_only_webarena_verified(monkeypatch):
    imported = _import_with_installed(monkeypatch, {"browsergym.webarena_verified"})

    assert _get_env_name("webarena_verified.23.410.1") == "browsergym/webarena_verified.23.410.1"
    assert imported == {"browsergym.webarena_verified"}
