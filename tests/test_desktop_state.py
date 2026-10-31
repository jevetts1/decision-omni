from decision_omni.data.desktop.state import desktop_state, domain, format_desktop_state

SNAPSHOT = {
    "focused_app": "Code",
    "apps": [
        {"name": "Safari", "windows": ["Keycloak"]},
        {"name": "Spotify", "windows": []},
        {"name": "Code", "windows": ["desktop.py — decision-omni"]},
    ],
    "safari_windows": [
        [
            {"title": "Issues", "url": "https://github.com/org/repo/issues", "current": False},
            {"title": "Keycloak", "url": "https://www.keycloak.org/", "current": True},
        ],
        [{"title": "Liquid AI", "url": "https://www.liquid.ai/blog/d1-open", "current": True}],
    ],
}


def test_domain_drops_www_and_path():
    assert domain("https://www.keycloak.org/") == "keycloak.org"
    assert domain("https://arxiv.org/pdf/2610.03935") == "arxiv.org"


def test_safari_tabs_go_under_safari_windows():
    safari = desktop_state(SNAPSHOT)["apps"][0]
    assert [window["visible"] for window in safari["windows"]] == [True, False]
    assert safari["windows"][0]["tabs"][1] == {
        "title": "Keycloak",
        "domain": "keycloak.org",
        "current": True,
    }


def test_other_apps_keep_their_windows():
    _, spotify, code = desktop_state(SNAPSHOT)["apps"]
    assert spotify["windows"] == []
    assert code["windows"] == [{"title": "desktop.py — decision-omni", "visible": True}]


FORMATTED = """\
Focused app: Code

Apps:
- Safari
  - window
    - tab: Issues (github.com)
    - tab: Keycloak (keycloak.org, current)
  - window (not visible)
    - tab: Liquid AI (liquid.ai, current)
- Spotify (no windows)
- Code
  - window: desktop.py — decision-omni"""


def test_format_desktop_state():
    assert format_desktop_state(desktop_state(SNAPSHOT)) == FORMATTED
