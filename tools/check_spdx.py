# SPDX-License-Identifier: GPL-3.0-or-later
"""Fail if a Python source file lacks the SPDX license header in its first two lines.

Usage: ``python tools/check_spdx.py [FILE ...]``.
Without arguments, checks ``src/``, ``tests/`` and ``tools/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

HEADER = "# SPDX-License-Identifier: GPL-3.0-or-later"


def missing_header(path: Path) -> bool:
    head = path.read_text(encoding="utf-8").splitlines()[:2]
    return HEADER not in head


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parent.parent
    files = [Path(a) for a in argv] or [
        p for d in ("src", "tests", "tools") for p in (root / d).rglob("*.py")
    ]
    bad = [p for p in files if p.suffix == ".py" and missing_header(p)]
    for p in bad:
        print(f"{p}: missing '{HEADER}'")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
