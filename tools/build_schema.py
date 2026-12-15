# SPDX-License-Identifier: GPL-3.0-or-later
"""Regenerate the committed QE input schemas from the vendored .def files.

Usage::

    python tools/build_schema.py            # all versions under schema/defs/
    python tools/build_schema.py --check    # fail if the committed JSON is out of date (CI)

Reads ``src/pwgui/core/qe/schema/defs/qe-<ver>/INPUT_*.def`` and writes
``src/pwgui/core/qe/schema/data/qe-<ver>/{pw,ph,pp}.json``. The output is deterministic (stable
order, sorted keys), so diffs between QE versions are readable. Never edit the JSON by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pwgui.core.qe.schema.defparser import parse_def_file  # noqa: E402
from pwgui.core.qe.schema.registry import DEF_FILES  # noqa: E402

SCHEMA = ROOT / "src" / "pwgui" / "core" / "qe" / "schema"


def render(def_path: Path, version: str) -> tuple[str, list[str]]:
    schema = parse_def_file(def_path, version)
    text = json.dumps(schema.to_json(), indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    return text, [f"{def_path.name}: {w}" for w in schema.warnings]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only verify the committed JSON")
    args = parser.parse_args(argv)
    stale: list[Path] = []
    for version_dir in sorted((SCHEMA / "defs").glob("qe-*")):
        version = version_dir.name.removeprefix("qe-")
        out_dir = SCHEMA / "data" / version_dir.name
        for program, def_name in DEF_FILES.items():
            def_path = version_dir / def_name
            if not def_path.exists():
                continue
            text, warnings = render(def_path, version)
            for w in warnings:
                print(f"warning: qe-{version} {w}", file=sys.stderr)
            out = out_dir / f"{program}.json"
            current = out.read_text(encoding="utf-8") if out.exists() else None
            if current == text:
                continue
            if args.check:
                stale.append(out)
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
            print(f"wrote {out.relative_to(ROOT)}")
    if stale:
        for path in stale:
            print(f"out of date: {path.relative_to(ROOT)}", file=sys.stderr)
        print("Run: python tools/build_schema.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
