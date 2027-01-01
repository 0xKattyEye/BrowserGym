import pytest

from browsergym.miniwob.all import ClickTestTask


def test_missing_miniwob_url_raises(monkeypatch):
    monkeypatch.delenv("MINIWOB_URL", raising=False)

    with pytest.raises(ValueError, match="MINIWOB_URL"):
        ClickTestTask(seed=42)


@pytest.mark.parametrize("env_url", ["", "   "])
def test_empty_miniwob_url_env_raises(monkeypatch, env_url):
    monkeypatch.setenv("MINIWOB_URL", env_url)

    with pytest.raises(ValueError, match="MINIWOB_URL"):
        ClickTestTask(seed=42)


@pytest.mark.parametrize("base_url", ["", "   "])
def test_empty_base_url_argument_raises(base_url):
    with pytest.raises(ValueError, match="MINIWOB_URL"):
        ClickTestTask(seed=42, base_url=base_url)


@pytest.mark.parametrize(
    "base_url,expected",
    [
        ("http://localhost:8080/miniwob/", "http://localhost:8080/miniwob/click-test.html"),
        ("http://localhost:8080/miniwob", "http://localhost:8080/miniwob/click-test.html"),
        (
            "http://localhost:8080/miniwob///",
            "http://localhost:8080/miniwob/click-test.html",
        ),
        (
            "file:///tmp/miniwob/html/miniwob/",
            "file:///tmp/miniwob/html/miniwob/click-test.html",
        ),
        (
            "file:///tmp/miniwob/html/miniwob",
            "file:///tmp/miniwob/html/miniwob/click-test.html",
        ),
        (" http://localhost:8080/miniwob ", "http://localhost:8080/miniwob/click-test.html"),
    ],
)
def test_base_url_trailing_slash_normalized(base_url, expected):
    task = ClickTestTask(seed=42, base_url=base_url)
    assert task.url == expected


def test_explicit_base_url_overrides_empty_env(monkeypatch):
    monkeypatch.setenv("MINIWOB_URL", "")

    task = ClickTestTask(seed=42, base_url="http://localhost:8080/miniwob")
    assert task.url == "http://localhost:8080/miniwob/click-test.html"
