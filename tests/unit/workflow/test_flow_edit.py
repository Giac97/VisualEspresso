# SPDX-License-Identifier: GPL-3.0-or-later
"""Edits of a custom flow (M7 WP5)."""

import json

import pytest

from pwgui.core.qe.options import CALCULATIONS, PROPERTIES
from pwgui.core.workflow import flow_edit as edit
from pwgui.core.workflow.flow import (
    EXAMPLES,
    Flow,
    FlowError,
    FlowStep,
    check_flow,
    step_settings,
)

FLOW = Flow(
    "f",
    (
        FlowStep("a", "relax", None, {"relax.fmax_ev_ang": 0.05, "electrons.mixing_beta": 0.3}),
        FlowStep("a-dos", "dos", "a"),
        FlowStep("b", "scf", "a"),
        FlowStep("bands", "bands", "b"),
        FlowStep("c", "scf", "b"),
        FlowStep("w", "wannier", "c"),
    ),
)

WIN = {"exclude_bands": "1-4,6", "iprint": 2}


def tree(flow: Flow) -> dict[str, str | None]:
    return {s.name: s.after for s in flow.steps}


def test_a_flow_from_nothing() -> None:
    flow, first = edit.add_step(Flow("new", ()), "relax")
    flow, second = edit.add_step(flow, "relax", first)
    flow, dos = edit.add_step(flow, "dos", second)
    flow, last = edit.add_step(flow, "scf", dos)  # after the calculation of the DOS
    assert tree(flow) == {"relax": None, "relax-2": "relax", "dos": "relax-2", "scf": "relax-2"}
    assert (first, second, last) == ("relax", "relax-2", "scf")
    assert check_flow(flow) == []


def test_add_refusals() -> None:
    empty = Flow("new", ())
    for flow, kind, after in ((empty, "dos", None), (FLOW, "scf", None), (FLOW, "soup", "a")):
        with pytest.raises(FlowError):
            edit.add_step(flow, kind, after)


def test_remove() -> None:
    # its property goes, and the calculation after it follows the one before it
    assert tree(edit.remove_step(FLOW, "b")) == {"a": None, "a-dos": "a", "c": "a", "w": "c"}
    assert tree(edit.remove_step(FLOW, "bands")) == {
        k: v for k, v in tree(FLOW).items() if k != "bands"
    }
    first = edit.remove_step(FLOW, "a")
    assert tree(first) == {"b": None, "bands": "b", "c": "b", "w": "c"}
    assert check_flow(first) == []
    two = edit.move_step(FLOW, "c", "a")
    with pytest.raises(FlowError, match="one first step"):
        edit.remove_step(two, "a")
    assert edit.remove_step(Flow("x", (FlowStep("a", "scf"),)), "a").steps == ()


def test_rename() -> None:
    flow = edit.rename_step(FLOW, "b", " fine ")
    assert tree(flow)["bands"] == tree(flow)["c"] == "fine"
    for new in ("a", " "):
        with pytest.raises(FlowError):
            edit.rename_step(FLOW, "b", new)


def test_move_keeps_steps_after_the_one_they_follow() -> None:
    flow, _ = edit.add_step(FLOW, "relax", "c")
    moved = edit.move_step(flow, "bands", "relax")
    assert [s.name for s in moved.steps] == ["a", "a-dos", "b", "c", "w", "relax", "bands"]
    assert check_flow(moved) == []
    for name, after in (("b", "c"), ("b", "b"), ("a", "b"), ("b", "bands")):
        with pytest.raises(FlowError):
            edit.move_step(FLOW, name, after)


def test_change_kind_keeps_the_settings_that_fit() -> None:
    flow = edit.change_kind(FLOW, "a", "scf")
    assert flow.step("a").kind == "scf"
    assert flow.step("a").settings == {"electrons.mixing_beta": 0.3}
    with pytest.raises(FlowError):
        edit.change_kind(FLOW, "bands", "scf")


@pytest.mark.parametrize(
    ("step", "setting", "text", "value"),
    [
        (None, "kspacing", "0.2", 0.2),
        (None, "kspacing", "none", None),
        ("b", "precision", "low", "low"),
        ("b", "charge", "1", 1.0),
        ("b", "hubbard", "Fe-3d = 4, O-2p=2.5", {"Fe-3d": 4.0, "O-2p": 2.5}),
        ("b", "electrons.mixing_beta", "0.3", 0.3),
        ("b", "system.nosym", ".true.", True),
        ("bands", "path", "G-X", "G-X"),
        (
            "w",
            "wannier_win",
            "exclude_bands = 1-4,6; iprint = 2",
            {"exclude_bands": "1-4,6", "iprint": 2},
        ),
        ("bands", "nbnd", "12", 12),
    ],
)
def test_values_as_typed(step, setting, text, value) -> None:
    found = edit.parse_value(FLOW, step, setting, text)
    assert found == value
    assert edit.parse_value(FLOW, step, setting, edit.value_text(found)) == value
    flow = edit.with_setting(FLOW, step, setting, found)
    assert check_flow(flow) == []
    assert Flow.from_dict(json.loads(json.dumps(flow.to_dict()))) == flow
    assert setting not in edit.settings_of(edit.without_setting(flow, step, setting), step)


@pytest.mark.parametrize(
    ("step", "setting", "text"),
    [
        ("b", "precision", "best"),
        ("b", "charge", "much"),
        ("b", "hubbard", "4"),
        ("b", "electrons.nothing", "1"),
        ("b", "mixing_beta", "1"),
        ("b", "electrons.mixing_beta", "low"),
        ("bands", "electrons.mixing_beta", "0.3"),
        ("bands", "nbnd", "1.5"),
    ],
)
def test_values_that_are_none(step, setting, text) -> None:
    with pytest.raises(FlowError):
        edit.parse_value(FLOW, step, setting, text)


def test_every_default_can_be_typed_again() -> None:
    for kind in (*CALCULATIONS, *PROPERTIES):
        flow = Flow("x", (FlowStep("s", kind),))
        for name, (hint, default) in step_settings(kind).items():
            if default is None or default == {}:
                continue
            text = edit.value_text(default)
            found = edit.parse_value(flow, "s", name, text)
            assert (tuple(found) if isinstance(found, list) else found) == default, (kind, name)
            assert not edit.choices(hint) or text in edit.choices(hint)


def test_examples_survive_a_round_of_edits() -> None:
    for flow in EXAMPLES:
        last = flow.calculations[-1].name
        longer, name = edit.add_step(flow, "scf", last)
        assert edit.remove_step(longer, name) == flow
