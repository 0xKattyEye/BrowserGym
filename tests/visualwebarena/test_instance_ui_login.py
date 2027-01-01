from unittest.mock import MagicMock

import playwright.sync_api
import pytest

from browsergym.visualwebarena.instance import VisualWebArenaInstance


def _make_instance():
    inst = VisualWebArenaInstance.__new__(VisualWebArenaInstance)
    inst.urls = {
        "reddit": "http://reddit.test",
        "shopping": "http://shopping.test",
        "wikipedia": "http://wikipedia.test",
        "classifieds": "http://classifieds.test",
    }
    inst.credentials = {
        "reddit": {"username": "user", "password": "pass"},
        "shopping": {"username": "user", "password": "pass"},
        "classifieds": {"username": "user", "password": "pass"},
    }
    return inst


@pytest.mark.parametrize("site", ["reddit", "shopping", "wikipedia", "classifieds"])
def test_ui_login_closes_login_tab(site):
    page = MagicMock(spec=playwright.sync_api.Page)
    login_page = page.context.new_page.return_value

    _make_instance().ui_login(site=site, page=page)

    login_page.close.assert_called_once()
    page.close.assert_not_called()


@pytest.mark.parametrize("site", ["reddit", "shopping"])
def test_ui_login_closes_login_tab_when_login_times_out(site):
    page = MagicMock(spec=playwright.sync_api.Page)
    login_page = page.context.new_page.return_value
    login_page.get_by_label.return_value.fill.side_effect = playwright.sync_api.TimeoutError(
        "Timeout exceeded"
    )

    with pytest.raises(playwright.sync_api.TimeoutError):
        _make_instance().ui_login(site=site, page=page)

    login_page.close.assert_called_once()
    page.close.assert_not_called()


def test_ui_login_closes_login_tab_when_classifieds_login_fails():
    page = MagicMock(spec=playwright.sync_api.Page)
    login_page = page.context.new_page.return_value
    login_page.locator.return_value.fill.side_effect = playwright.sync_api.TimeoutError(
        "Timeout exceeded"
    )

    with pytest.raises(playwright.sync_api.TimeoutError):
        _make_instance().ui_login(site="classifieds", page=page)

    login_page.close.assert_called_once()
    page.close.assert_not_called()


def test_ui_login_closes_login_tab_when_navigation_fails():
    page = MagicMock(spec=playwright.sync_api.Page)
    login_page = page.context.new_page.return_value
    login_page.goto.side_effect = playwright.sync_api.TimeoutError("Navigation timeout")

    with pytest.raises(playwright.sync_api.TimeoutError):
        _make_instance().ui_login(site="shopping", page=page)

    login_page.close.assert_called_once()
    page.close.assert_not_called()


def test_ui_login_closes_login_tab_on_unknown_site():
    page = MagicMock(spec=playwright.sync_api.Page)
    login_page = page.context.new_page.return_value
    inst = _make_instance()
    inst.urls["unknown"] = "http://unknown.test"

    with pytest.raises(ValueError):
        inst.ui_login(site="unknown", page=page)

    login_page.close.assert_called_once()
    page.close.assert_not_called()


def test_ui_login_closes_login_tab_on_missing_credentials():
    page = MagicMock(spec=playwright.sync_api.Page)
    login_page = page.context.new_page.return_value
    inst = _make_instance()
    del inst.credentials["classifieds"]

    with pytest.raises(KeyError):
        inst.ui_login(site="classifieds", page=page)

    login_page.close.assert_called_once()
    page.close.assert_not_called()
