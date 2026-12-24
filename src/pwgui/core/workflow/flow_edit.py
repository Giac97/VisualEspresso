# SPDX-License-Identifier: GPL-3.0-or-later
"""Edits of a custom flow (M7 WP5): each returns a new :class:`~pwgui.core.workflow.flow.Flow`.

An edit keeps every step after the one it follows. It does not have to give a correct flow
(:func:`~pwgui.core.workflow.flow.check_flow` says what is left to do), but it never gives one
whose tree is broken: that is a FlowError.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Iterable, Mapping
from typing import Any, Literal

from pwgui.core.qe.options import CALCULATIONS, PROPERTIES
from pwgui.core.qe.schema.model import Variable
from pwgui.core.qe.schema.registry import load_schema
from pwgui.core.workflow.flow import (
    Flow,
    FlowError,
    FlowStep,
    describe_type,
    step_settings,
    variable_of,
)
from pwgui.errors import PwguiError


def unique_name(flow: Flow, wanted: str) -> str:
    """``wanted``, or ``wanted-2``, ``wanted-3`` … if a step has that name."""
    names = {s.name for s in flow.steps}
    name, n = wanted, 1
    while name in names:
        n += 1
        name = f"{wanted}-{n}"
    return name


def _ordered(steps: Iterable[FlowStep]) -> tuple[FlowStep, ...]:
    """The steps in their order, but none before the one it follows."""
    left, out = list(steps), []
    done: set[str | None] = {None}
    while left:
        ready = next((s for s in left if s.after in done), None)
        if ready is None:
            raise FlowError(f"Step {left[0].name!r} would follow itself or a missing step.")
        left.remove(ready)
        out.append(ready)
        done.add(ready.name)
    return tuple(out)


def _with(flow: Flow, steps: Iterable[FlowStep]) -> Flow:
    return dataclasses.replace(flow, steps=_ordered(steps))


def below(flow: Flow, name: str) -> set[str]:
    """``name`` and every step under it."""
    found = {name}
    for step in flow.steps:  # a step comes after the one it follows
        if step.after in found:
            found.add(step.name)
    return found


def calculation_at(flow: Flow, name: str) -> str:
    """``name`` if it is a calculation, else the one it belongs to."""
    step = flow.step(name)
    return step.name if step.is_calculation or step.after is None else step.after


def add_step(flow: Flow, kind: str, after: str | None = None) -> tuple[Flow, str]:
    """The flow with a new step below ``after`` (a property stands for its calculation; None: the
    first step), and the step's name."""
    if kind not in CALCULATIONS and kind not in PROPERTIES:
        raise FlowError(f"Unknown kind of step {kind!r}.")
    if after is None:
        if flow.steps:
            raise FlowError("The flow has its first step already: choose the one to follow.")
        if kind not in CALCULATIONS:
            raise FlowError("A flow starts with a calculation: add one before its properties.")
    else:
        after = calculation_at(flow, after)
    name = unique_name(flow, kind)
    return _with(flow, (*flow.steps, FlowStep(name, kind, after))), name


def remove_step(flow: Flow, name: str) -> Flow:
    """Without the step. The properties below a calculation go with it; the calculations below it
    then follow the one above."""
    step = flow.step(name)
    gone = {name} | {s.name for s in flow.after(name) if not s.is_calculation}
    after = [s for s in flow.after(name) if s.is_calculation]
    if step.after is None and len(after) > 1:
        raise FlowError(
            f"{name!r} is the first step, and {len(after)} calculations follow it: a flow has "
            "one first step. Move them below one another first."
        )
    return _with(
        flow,
        (
            dataclasses.replace(s, after=step.after) if s.after == name else s
            for s in flow.steps
            if s.name not in gone
        ),
    )


def rename_step(flow: Flow, name: str, new: str) -> Flow:
    new = new.strip()
    flow.step(name)
    if new != name and any(s.name == new for s in flow.steps):
        raise FlowError(f"There is already a step named {new!r}.")
    if not new:
        raise FlowError("A step needs a name.")
    return _with(
        flow,
        (
            dataclasses.replace(
                s,
                name=new if s.name == name else s.name,
                after=new if s.after == name else s.after,
            )
            for s in flow.steps
        ),
    )


def move_step(flow: Flow, name: str, after: str) -> Flow:
    """The step, with everything under it, below another calculation."""
    step = flow.step(name)
    after = calculation_at(flow, after)
    if step.after is None:
        raise FlowError(f"{name!r} is the first step: it follows no other.")
    if after in below(flow, name):
        raise FlowError(f"{name!r} cannot follow itself or a step under it.")
    return _with(
        flow, (dataclasses.replace(s, after=after) if s.name == name else s for s in flow.steps)
    )


def change_kind(flow: Flow, name: str, kind: str) -> Flow:
    """Another calculation in place of this one, with those of its settings that it has too."""
    if not flow.step(name).is_calculation or kind not in CALCULATIONS:
        raise FlowError("Only a calculation can become another one: remove the property instead.")
    known = step_settings(kind)
    return _with(
        flow,
        (
            dataclasses.replace(
                s,
                kind=kind,
                settings={
                    k: v for k, v in s.settings.items() if k in known or variable_of(k) is not None
                },
            )
            if s.name == name
            else s
            for s in flow.steps
        ),
    )


def settings_of(flow: Flow, name: str | None) -> Mapping[str, Any]:
    """The settings of a step, or (None) those that all calculations share."""
    return flow.settings if name is None else flow.step(name).settings


def known_settings(flow: Flow, name: str | None) -> dict[str, tuple[Any, Any]]:
    """The settings that a step, or (None) any calculation of the flow, takes."""
    if name is not None:
        return step_settings(flow.step(name).kind)
    found: dict[str, tuple[Any, Any]] = {}
    for kind in CALCULATIONS:
        if not flow.steps or any(s.kind == kind for s in flow.steps):
            for key, value in step_settings(kind).items():
                found.setdefault(key, value)
    return found


def with_setting(flow: Flow, name: str | None, setting: str, value: Any) -> Flow:
    """With one setting of a step (None: common to all calculations)."""
    settings = {**settings_of(flow, name), setting: value}
    return _with_settings_of(flow, name, settings)


def without_setting(flow: Flow, name: str | None, setting: str) -> Flow:
    settings = {k: v for k, v in settings_of(flow, name).items() if k != setting}
    return _with_settings_of(flow, name, settings)


def _with_settings_of(flow: Flow, name: str | None, settings: Mapping[str, Any]) -> Flow:
    if name is None:
        return dataclasses.replace(flow, settings=settings)
    return _with(
        flow,
        (dataclasses.replace(s, settings=settings) if s.name == name else s for s in flow.steps),
    )


# --------------------------------------------------------------------------- values as text
def value_text(value: Any) -> str:
    """A setting's value as :func:`parse_value` reads it."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list | tuple):
        return ", ".join(map(value_text, value))
    if isinstance(value, Mapping):
        items = [f"{k} = {value_text(v)}" for k, v in value.items()]
        return ("; " if any("," in i for i in items) else ", ").join(items)
    return f"{value:g}" if isinstance(value, float) and float(f"{value:g}") == value else str(value)


def choices(hint: Any) -> tuple[str, ...]:
    """The values to choose from, for a setting that has only some; else nothing."""
    if hint is bool:
        return ("true", "false")
    if typing.get_origin(hint) is Literal:
        return tuple(map(str, typing.get_args(hint)))
    found = [choices(a) for a in typing.get_args(hint) if a is not type(None)]
    return (*found[0], "none") if len(found) == 1 and found[0] and not _is_tuple(hint) else ()


def _is_tuple(hint: Any) -> bool:
    return typing.get_origin(hint) is tuple


def _parse(hint: Any, text: str) -> Any:
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin is Literal:
        for arg in args:
            if str(arg) == text:
                return arg
    elif origin is tuple:
        return [_parse(args[0], part) for part in text.replace(",", " ").split()]
    elif args and origin is not None and origin is not Mapping and not _is_mapping(hint):
        for arg in args:  # one type or another; text takes anything, so it comes last
            if arg is not str:
                try:
                    return _parse(arg, text)
                except ValueError:
                    continue
        if str in args:
            return text
    elif hint is type(None):
        if text.lower() == "none":
            return None
    elif hint is bool:
        found = {"true": True, "false": False, "yes": True, "no": False}.get(text.lower())
        if found is not None:
            return found
    elif hint in (int, float):
        return hint(text)
    elif hint is str:
        return text
    else:  # Fe-3d = 4, O-2p = 2
        pairs = [part.partition("=") for part in text.split(";" if ";" in text else ",")]
        if all(key.strip() and value.strip() for key, _, value in pairs):
            return {key.strip(): _number(value.strip()) for key, _, value in pairs}
    raise ValueError(text)


def _number(text: str) -> int | float | str:
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            continue
    return text


def _is_mapping(hint: Any) -> bool:
    origin = typing.get_origin(hint) or hint
    return isinstance(origin, type) and issubclass(origin, Mapping)


def find_variable(setting: str) -> Variable | None:
    """The pw.x variable that a setting such as ``electrons.mixing_beta`` names."""
    found = variable_of(setting)
    if found is None:
        return None
    return load_schema("pw").find(found[1].partition("(")[0], found[0])


def parse_value(flow: Flow, name: str | None, setting: str, text: str) -> Any:
    """What a user typed for a setting, as a flow's file has it; FlowError if it is no value of
    it. Its range is for :func:`~pwgui.core.workflow.flow.check_flow`."""
    text = text.strip()
    known = known_settings(flow, name)
    if setting in known:
        hint = known[setting][0]
        try:
            return _parse(hint, text)
        except ValueError:
            what = describe_type(hint)
            if _is_mapping(hint):
                example = "Fe-3d = 4, O-2p = 2" if setting == "hubbard" else "a = 1, b = 2"
                what = f"names and values such as {example}"
            raise FlowError(f"{setting}: expected {what}, not {text!r}.") from None
    found = find_variable(setting)
    if found is None or not (name is None or flow.step(name).is_calculation):
        raise FlowError(
            f"{setting!r} is not a variable of pw.x: write its namelist too, such as "
            "electrons.mixing_beta."
        )
    try:
        return found.parse_value(text)
    except PwguiError as exc:
        raise FlowError(f"{setting}: {exc}") from None


__all__ = [
    "add_step",
    "below",
    "calculation_at",
    "change_kind",
    "choices",
    "find_variable",
    "known_settings",
    "move_step",
    "parse_value",
    "remove_step",
    "rename_step",
    "settings_of",
    "unique_name",
    "value_text",
    "with_setting",
    "without_setting",
]
