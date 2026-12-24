# SPDX-License-Identifier: GPL-3.0-or-later
"""``pwgui flow``: custom workflows (M7 WP4), which ``run --flow`` and ``batch run --flow`` run."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any


def add_parser(sub: Any) -> None:
    p = sub.add_parser(
        "flow",
        help="custom workflows: list, show, check and save them (`run --flow` runs one)",
        description="A flow is a JSON file: calculations that start from each other's final "
        "structure, and properties below them. Start from an example: "
        "`pwgui flow show relax-twice --json > my-flow.json`.",
    )
    actions = p.add_subparsers(dest="action", metavar="ACTION", required=True)
    actions.add_parser("list", help="the saved flows and the examples")
    show = actions.add_parser("show", help="the steps of a flow and what is wrong with it")
    show.add_argument("flow", help="a .json file, or the name of a saved flow or an example")
    show.add_argument("--json", action="store_true", help="print the file itself")
    save = actions.add_parser("save", help="keep a flow under a name, for `--flow NAME`")
    save.add_argument("file", type=Path, help="the .json file")
    save.add_argument("--name", help="name to keep it under (default: the one in the file)")
    save.add_argument("--overwrite", action="store_true", help="replace the one of that name")
    settings = actions.add_parser("settings", help="the settings a kind of step takes")
    settings.add_argument("kind", help="scf, relax, vc-relax, md, vc-md, bands, dos, phonons, …")


def _settings_text(settings: Any) -> str:
    return ", ".join(f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in settings.items())


def run(args: argparse.Namespace) -> int:
    from pwgui.core.qe.options import CALCULATIONS, PROPERTIES
    from pwgui.core.workflow import flow as flows

    if args.action == "list":
        saved, problems = flows.saved_flows()
        for title, group in (("saved", saved), ("example", flows.EXAMPLES)):
            for f in group:
                steps = " → ".join(s.name for s in f.steps)
                print(f"{f.name:<20} {title:<8} {f.description or steps}")
        for problem in problems:
            print(f"warning: {problem}", file=sys.stderr)
        return 0
    if args.action == "settings":
        if args.kind not in (*CALCULATIONS, *PROPERTIES):
            known = ", ".join((*CALCULATIONS, *PROPERTIES))
            raise flows.FlowError(f"Unknown kind of step {args.kind!r}; use {known}.")
        for name, (hint, default) in flows.step_settings(args.kind).items():
            value = "" if default is None else f" ({json.dumps(default, default=dict)})"
            print(f"{name:<28} {flows.describe_type(hint)}{value}")
        if args.kind in CALCULATIONS:
            print("NAMELIST.VARIABLE            a variable of pw.x, e.g. electrons.mixing_beta")
        return 0
    if args.action == "save":
        f = flows.read_flow(args.file)
        if args.name:
            f = dataclasses.replace(f, name=args.name)
        print(f"saved as {flows.save_flow(f, overwrite=args.overwrite)}")
        return 0
    f = flows.find_flow(args.flow)
    if args.json:
        print(json.dumps(f.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(f"{f.name}{': ' + f.description if f.description else ''}")
    if f.settings:
        print(f"  all calculations: {_settings_text(f.settings)}")
    for depth, step in f.lines():
        settings = f"  {_settings_text(step.settings)}" if step.settings else ""
        kind = "" if step.kind == step.name else f" ({step.kind})"
        print(f"  {'  ' * depth}{step.name}{kind}{settings}")
    issues = flows.check_flow(f)
    for name, issue in issues:
        print(f"{name + ': ' if name else ''}{issue}  ({issue.code})", file=sys.stderr)
    return 1 if issues else 0
