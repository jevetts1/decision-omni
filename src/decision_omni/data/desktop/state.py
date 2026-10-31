"""Turning a raw desktop snapshot (from `capture`) into a state, and the state into
text for the prompt."""

from urllib.parse import urlsplit


def domain(url: str) -> str:
    host = urlsplit(url).hostname or url
    return host.removeprefix("www.")


def safari_window(tabs: list[dict], seen_titles: list[str]) -> dict:
    """System Events titles a Safari window after its current tab and only lists windows on the
    current desktop, so a window whose current tab it can't see is not visible."""
    current = next((tab["title"] for tab in tabs if tab["current"]), None)
    return {
        "visible": current in seen_titles,
        "tabs": [
            {"title": tab["title"], "domain": domain(tab["url"]), "current": tab["current"]}
            for tab in tabs
        ],
    }


def desktop_state(snapshot: dict) -> dict:
    """The state from a raw snapshot: Safari's tabs under Safari's windows, domains instead of
    URLs, and a visible flag on every window."""
    apps = []
    for app in snapshot["apps"]:
        if app["name"] == "Safari":
            windows = [safari_window(tabs, app["windows"]) for tabs in snapshot["safari_windows"]]
        else:
            windows = [{"title": title, "visible": True} for title in app["windows"]]
        apps.append({"name": app["name"], "windows": windows})
    return {"focused_app": snapshot["focused_app"], "apps": apps}


def format_window(window: dict) -> list[str]:
    hidden = "" if window["visible"] else " (not visible)"
    if "tabs" not in window:
        return [f"  - window: {window['title']}{hidden}"]
    lines = [f"  - window{hidden}"]
    for tab in window["tabs"]:
        current = ", current" if tab["current"] else ""
        lines.append(f"    - tab: {tab['title']} ({tab['domain']}{current})")
    return lines


def format_desktop_state(state: dict) -> str:
    """The state as an indented list: fewer tokens than JSON, and names keep the tokens they
    have in ordinary text."""
    lines = [f"Focused app: {state['focused_app']}", "", "Apps:"]
    for app in state["apps"]:
        lines.append(f"- {app['name']}" + ("" if app["windows"] else " (no windows)"))
        for window in app["windows"]:
            lines += format_window(window)
    return "\n".join(lines)
