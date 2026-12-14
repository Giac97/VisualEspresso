# SPDX-License-Identifier: GPL-3.0-or-later
"""``pwgui`` command-line entry point.

The desktop application is started with ``pwgui-gui`` (or ``python -m pwgui.gui``), so this module
stays GUI-free. Each subcommand is a thin wrapper over :mod:`pwgui.core` / :mod:`pwgui.config`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from pwgui import __version__
from pwgui.config import KEYS, Config, default_config_path
from pwgui.core.qe.version import detect_qe_version
from pwgui.errors import PwguiError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pwgui",
        description="PWGui command-line tools for Quantum ESPRESSO.",
        epilog="Start the desktop application with 'pwgui-gui'.",
    )
    parser.add_argument("--version", action="version", version=f"pwgui {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    config = sub.add_parser("config", help="show or change the configuration")
    csub = config.add_subparsers(dest="action", metavar="ACTION", required=True)
    csub.add_parser("show", help="print the effective configuration (file + environment)")
    csub.add_parser("path", help="print the configuration file path")
    csub.add_parser("keys", help="list the configuration keys with their meaning")
    get = csub.add_parser("get", help="print one value")
    get.add_argument("key", choices=list(KEYS), metavar="KEY")
    set_ = csub.add_parser("set", help="set one value in the configuration file")
    set_.add_argument("key", choices=list(KEYS), metavar="KEY")
    set_.add_argument("value", help="new value; an empty string resets it")

    qe = sub.add_parser("qe-version", help="find a QE executable and print its version")
    qe.add_argument("program", nargs="?", default="pw.x", help="executable name (default pw.x)")
    qe.add_argument("--exe", type=Path, help="explicit executable path instead of the config")
    return parser


def _cmd_config(args: argparse.Namespace) -> int:
    if args.action == "path":
        print(default_config_path())
        return 0
    if args.action == "keys":
        for name, key in KEYS.items():
            print(f"{name}\n    {key.help}")
        return 0
    if args.action == "set":
        cfg = Config.load_file().with_value(args.key, args.value)
        path = cfg.save()
        print(f"{args.key} = {cfg.get(args.key)!r}  (saved to {path})")
        return 0
    effective = Config.load()
    if args.action == "get":
        print(effective.get(args.key))
        return 0
    file_cfg = Config.load_file()
    print(f"# {effective.source or default_config_path()}")
    for name in KEYS:
        value = effective.get(name)
        note = "   # from environment" if value != file_cfg.get(name) else ""
        print(f"{name} = {value!r}{note}")
    dirs = ", ".join(str(d) for d in effective.effective_pseudo_dirs())
    print(f"# pseudopotential directories in use: {dirs}")
    return 0


def _cmd_qe_version(args: argparse.Namespace) -> int:
    exe = args.exe
    if exe is None:
        cfg = Config.load()
        exe = cfg.find_executable(args.program)
        if exe is None:
            where = f"in {cfg.qe_bin_dir}" if cfg.qe_bin_dir else "on PATH"
            print(
                f"error: {args.program} not found {where}. "
                "Set it with: pwgui config set qe.bin_dir /path/to/qe/bin",
                file=sys.stderr,
            )
            return 1
    info = detect_qe_version(exe)
    if info is None:
        print(f"error: {exe} did not print a Quantum ESPRESSO banner.", file=sys.stderr)
        return 1
    print(f"{exe}: {info.describe()}")
    if info.git_commit:
        print(f"git commit: {info.git_commit}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "config":
            return _cmd_config(args)
        if args.command == "qe-version":
            return _cmd_qe_version(args)
    except PwguiError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
