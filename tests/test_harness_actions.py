import re

from decision_omni.harness.actions import ACTIONS, TARGETS, app_targets, keystroke_script

SNAPSHOT = {"focused_app": "Ghostty", "apps": [{"name": "Ghostty"}, {"name": "Code"}]}


def test_action_names_are_unique_snake_case():
    names = [action.name for action in ACTIONS]
    assert len(names) == len(set(names))
    assert all(re.fullmatch(r"[a-z]+(_[a-z]+)*", name) for name in names)


def test_every_target_is_a_known_kind():
    assert {action.target for action in ACTIONS} <= TARGETS


def test_only_quit_and_reload_are_not_reversible():
    assert {a.name for a in ACTIONS if not a.reversible} == {"app_quit", "browser_reload"}


def test_app_targets_are_running_apps_then_usual_ones_not_running():
    assert app_targets("app", SNAPSHOT, ["Code", "Spotify"]) == ["Ghostty", "Code", "Spotify"]


def test_running_app_targets_are_running_apps_only():
    assert app_targets("running app", SNAPSHOT, ["Spotify"]) == ["Ghostty", "Code"]


def test_keystroke_script():
    assert keystroke_script("r", ()) == 'tell application "System Events" to keystroke "r"'
    assert keystroke_script("[", ("command", "shift")) == (
        'tell application "System Events" to keystroke "[" using {command down, shift down}'
    )
