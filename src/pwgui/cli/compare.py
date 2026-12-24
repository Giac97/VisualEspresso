# SPDX-License-Identifier: GPL-3.0-or-later
"""``pwgui compare``: the runs of a project side by side (M7 WP2)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from pwgui.core.compare import (
    compare,
    comparison_csv,
    default_quantities,
    load_runs,
    parse_quantities,
    sort_key,
    value_text,
)
from pwgui.errors import PwguiError


def add_parser(sub: Any) -> None:
    p = sub.add_parser(
        "compare",
        help="the runs of a project in one table: energies, gaps, volumes, properties, settings",
        description="ΔE is relative to the lowest energy per atom of the same composition, or to "
        "--reference. Formation energies need runs of the pure elements in the table. Both are "
        "left out where the runs' methods differ.",
    )
    p.add_argument("project", type=Path, help="the .pwgui project")
    p.add_argument("runs", nargs="*", help="ids of calculations or workflows (default: all)")
    p.add_argument("--batch", metavar="B", help="only the runs of this batch (id or name)")
    p.add_argument("--quantities", metavar="LIST", help="comma-separated keys (see --list)")
    p.add_argument("--sort", metavar="KEY", help="sort by this quantity, lowest first")
    p.add_argument("--reference", metavar="ID", help="the run ΔE is relative to")
    p.add_argument("--csv", type=Path, metavar="FILE", help="write the table with all its digits")
    p.add_argument("--list", action="store_true", help="list the quantities these runs have")


def run(args: argparse.Namespace) -> int:
    from pwgui.core.project.store import Project

    def run_id(project: Project, prefix: str) -> str:
        kind, ident = project.resolve(prefix)
        if kind == "structure":
            raise PwguiError(f"{prefix} is a structure; give calculations or workflows.")
        if kind == "calculation":  # a step stands for its workflow
            ident = project.get_calculation(ident).workflow_id or ident
        return ident

    with Project.open(args.project) as project:
        project.sync_jobs()
        ids = [run_id(project, r) for r in args.runs]
        if args.batch:
            ids += [m.id for m in project.batch_members(project.find_batch(args.batch).id)]
        reference = run_id(project, args.reference) if args.reference else None
        table = compare(load_runs(project, ids or None), reference)
    if not table.runs:
        print("error: no run with results yet.", file=sys.stderr)
        return 1
    if args.list:
        for q in table.available():
            print(f"{q.key:<20} {q.title}")
        return 0
    quantities = parse_quantities(args.quantities) if args.quantities else default_quantities(table)
    rows = list(table.runs)
    if args.sort:
        (by,) = parse_quantities(args.sort)[:1] or (None,)
        if by is not None:
            rows.sort(key=lambda r: sort_key(r.values.get(by.key)))
    cells = [["Run", "Formula", "Status", *(q.title for q in quantities)]]
    cells += [
        [r.label, r.formula, r.status, *(value_text(q, r.values.get(q.key)) for q in quantities)]
        for r in rows
    ]
    widths = [max(len(row[i]) for row in cells) for i in range(len(cells[0]))]
    for row in cells:
        texts = [
            text.ljust(w) if i < 3 else text.rjust(w)
            for i, (text, w) in enumerate(zip(row, widths, strict=True))
        ]
        print("  ".join(texts).rstrip())
    for note in table.notes:
        print(f"note: {note}", file=sys.stderr)
    if args.csv:
        args.csv.write_text(comparison_csv(table, quantities), encoding="utf-8")
        print(f"wrote {args.csv}")
    return 0
