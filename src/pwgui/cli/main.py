# SPDX-License-Identifier: GPL-3.0-or-later
"""``pwgui`` command-line entry point.

Subcommands arrive with M0 WP10; see docs/implementation/M0.md. The desktop application
is started with ``pwgui-gui`` (or ``python -m pwgui.gui``), so this module stays GUI-free.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from pwgui import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pwgui",
        description="PWGui command-line tools for Quantum ESPRESSO.",
        epilog="Start the desktop application with 'pwgui-gui'.",
    )
    parser.add_argument("--version", action="version", version=f"pwgui {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
