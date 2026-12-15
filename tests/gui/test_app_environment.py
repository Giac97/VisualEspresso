# SPDX-License-Identifier: GPL-3.0-or-later
"""Platform choice at start-up (``gui/app.py``): VTK needs X11, so a Wayland session uses
XWayland, but only when the X server accepts us. A stale ``XAUTHORITY`` (GNOME Shell restarted
and Xwayland got a new cookie file) used to make Qt abort with "could not connect to display"."""

import os

import pytest

from pwgui.gui.app import _prepare_environment

pytestmark = pytest.mark.gui


@pytest.fixture
def wayland(tmp_path) -> dict[str, str]:
    stale = tmp_path / ".mutter-Xwaylandauth.OLD111"
    fresh = tmp_path / ".mutter-Xwaylandauth.NEW222"
    stale.write_bytes(b"old")
    fresh.write_bytes(b"new")
    os.utime(stale, (1_000_000, 1_000_000))  # older
    return {
        "WAYLAND_DISPLAY": "wayland-0",
        "DISPLAY": ":0",
        "XAUTHORITY": str(stale),
    }


def accepts(*cookies: str):
    """A fake X probe that accepts only the named cookie files (by basename)."""
    seen: list[str | None] = []

    def probe(env) -> bool:
        cookie = env.get("XAUTHORITY")
        seen.append(os.path.basename(cookie) if cookie else None)
        return bool(cookie) and os.path.basename(cookie) in cookies

    probe.seen = seen  # type: ignore[attr-defined]
    return probe


def test_reachable_x_uses_xcb(wayland) -> None:
    notes = _prepare_environment(wayland, accepts(".mutter-Xwaylandauth.OLD111"), "linux")
    assert wayland["QT_QPA_PLATFORM"] == "xcb"
    assert wayland["XAUTHORITY"].endswith("OLD111")
    assert notes == []


def test_stale_xauthority_switches_to_the_working_cookie(wayland) -> None:
    probe = accepts(".mutter-Xwaylandauth.NEW222")
    notes = _prepare_environment(wayland, probe, "linux")
    assert wayland["QT_QPA_PLATFORM"] == "xcb"
    assert wayland["XAUTHORITY"].endswith("NEW222")
    assert "PWGUI_NO_3D" not in wayland
    assert len(notes) == 1
    assert "OLD111" in notes[0]
    assert "NEW222" in notes[0]


def test_unreachable_x_falls_back_to_wayland_without_3d(wayland) -> None:
    notes = _prepare_environment(wayland, accepts(), "linux")
    assert "QT_QPA_PLATFORM" not in wayland  # Qt picks native Wayland
    assert wayland["PWGUI_NO_3D"] == "1"
    assert wayland["XAUTHORITY"].endswith("OLD111")  # left as it was
    assert "3D view is disabled" in notes[0]
    assert "log out and in" in notes[0]


def test_explicit_platform_or_no_3d_is_not_probed(wayland) -> None:
    probe = accepts()
    explicit = {**wayland, "QT_QPA_PLATFORM": "wayland"}
    assert _prepare_environment(explicit, probe, "linux") == []
    assert explicit["QT_QPA_PLATFORM"] == "wayland"
    no_3d = {**wayland, "PWGUI_NO_3D": "1"}
    assert _prepare_environment(no_3d, probe, "linux") == []
    assert "QT_QPA_PLATFORM" not in no_3d
    x11 = {"DISPLAY": ":0"}  # an X11 session: nothing to decide
    assert _prepare_environment(x11, probe, "linux") == []
    assert _prepare_environment(dict(wayland), probe, "darwin") == []
    assert probe.seen == []
