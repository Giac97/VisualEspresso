# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable pw.x input decks ("use elsewhere").

A deck is a directory with ``pw.in``, the pseudopotentials (copied by default), the structure,
``run.sh`` (runs unchanged on this machine; overridable with ``PW``/``MPIRUN``/``NP``/``NK``), a
Slurm template, a README and ``pwgui.json`` (machine-readable, re-importable with
:func:`load_deck`).
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import re
import shlex
import shutil
import string
from collections.abc import Iterable, Sequence
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from pwgui import __version__
from pwgui.config import Config
from pwgui.core.qe.pseudos import PseudoInfo, PseudoLibrary, file_md5
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.io import write_structure
from pwgui.core.structure.model import Structure
from pwgui.errors import PwguiError

DECK_FORMAT = "pwgui-deck"
DECK_FORMAT_VERSION = 1
DECK_PSEUDO_DIR = "pseudo"
Script = Literal["local", "slurm"]


class ExportError(PwguiError):
    """The deck cannot be written (destination not empty, unreadable pseudopotential, …)."""


def _template(name: str) -> string.Template:
    text = resources.files("pwgui.core.run").joinpath("templates", name).read_text("utf-8")
    return string.Template(text)


def export_deck(
    calc: PwCalculation,
    dest: str | Path,
    *,
    copy_pseudos: bool = True,
    scripts: Sequence[Script] = ("local", "slurm"),
    run_spec: RunSpec | None = None,
    config: Config | None = None,
    overwrite: bool = False,
    force: bool = False,
    name: str | None = None,
) -> Path:
    """Write a deck into ``dest`` and return it.

    Refuses a non-empty ``dest`` unless ``overwrite``, and an input with error-level issues unless
    ``force`` (raises ValidationError). ``config`` provides run.sh's default pw.x and launcher.
    """
    dest = Path(dest)
    spec = run_spec or RunSpec()
    cfg = config or Config()
    if dest.exists() and not dest.is_dir():
        raise ExportError(f"{dest} exists and is not a directory.")
    if dest.is_dir() and any(dest.iterdir()) and not overwrite:
        raise ExportError(
            f"{dest} is not empty. Choose an empty or new directory, or allow overwriting."
        )
    pseudo_dir = Path(".") / DECK_PSEUDO_DIR if copy_pseudos else calc.resolved_pseudo_dir()
    deck_calc = dataclasses.replace(calc, pseudo_dir=pseudo_dir)
    text = deck_calc.to_text(force=force)  # validates (ValidationError on errors)

    dest.mkdir(parents=True, exist_ok=True)
    files: list[str] = ["pw.in"]
    (dest / "pw.in").write_text(text)
    md5s = {kind: (info, file_md5(info.path)) for kind, info in calc.pseudos.items()}
    if copy_pseudos:
        target = dest / DECK_PSEUDO_DIR
        target.mkdir(exist_ok=True)
        for info, _digest in _unique(md5s.values()):
            try:
                shutil.copy2(info.path, target / info.filename)
            except OSError as exc:
                raise ExportError(f"Cannot copy {info.path}: {exc.strerror or exc}.") from exc
            files.append(f"{DECK_PSEUDO_DIR}/{info.filename}")

    s = calc.structure
    write_structure(s, dest / "structure.extxyz")
    try:
        write_structure(s, dest / "structure.cif", format="cif")
        files.append("structure.cif")
    except Exception:  # CIF is a convenience; extxyz and pwgui.json are lossless
        (dest / "structure.cif").unlink(missing_ok=True)
    files.append("structure.extxyz")

    label = name or s.label or s.formula
    date = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    exe = cfg.find_executable("pw.x")
    pw = str(exe) if exe is not None else "pw.x"
    mpirun = cfg.mpirun or "mpirun"
    npool = spec.npool or 1
    values: dict[str, Any] = {
        "name": label.replace("\n", " "),
        "job_name": re.sub(r"[^A-Za-z0-9._-]+", "_", label)[:40] or "pw",
        "pwgui_version": __version__,
        "date": date,
        "qe_version": deck_calc.schema.qe_version,
        "pw": shlex.quote(pw),
        "mpirun": shlex.quote(mpirun),
        "pw_text": pw,
        "mpirun_text": mpirun + ("" if cfg.mpirun else "  (not configured: from PATH)"),
        "nprocs": spec.nprocs,
        "npool": npool,
        "omp_threads": spec.omp_threads,
        "pool_args": f"-nk {npool} " if npool > 1 else "",
    }
    if "local" in scripts:
        path = dest / "run.sh"
        path.write_text(_template("run.sh").substitute(values))
        path.chmod(0o755)
        files.append("run.sh")
    if "slurm" in scripts:
        (dest / "job.slurm").write_text(_template("job.slurm").substitute(values))
        files.append("job.slurm")

    table = "\n".join(
        f"  {kind:<4} {info.filename:<40} {digest}" for kind, (info, digest) in md5s.items()
    )
    if copy_pseudos:
        pseudo_line = (
            f"  {DECK_PSEUDO_DIR}/          the pseudopotential files (pseudo_dir = './pseudo')"
        )
        note = ""
    else:
        pseudo_line = f"  (pseudopotentials not copied: pseudo_dir = '{pseudo_dir}')"
        note = (
            "\nThe pseudopotentials were NOT copied. On another machine, put the files listed "
            "above in one directory, check their md5 sums (md5sum *.UPF), and change pseudo_dir "
            "in pw.in."
        )
    readme = _template("README.txt").substitute(
        values, pseudo_line=pseudo_line, pseudo_table=table, pseudo_note=note
    )
    (dest / "README.txt").write_text(readme)
    files.append("README.txt")

    files.append("pwgui.json")
    manifest = {
        "format": DECK_FORMAT,
        "format_version": DECK_FORMAT_VERSION,
        "pwgui_version": __version__,
        "created": date,
        "name": label,
        "qe_schema_version": deck_calc.schema.qe_version,
        "structure": s.to_dict(),
        "calculation": deck_calc.to_dict(md5=lambda info: _md5_of(md5s, info)),
        "run": {"nprocs": spec.nprocs, "npool": spec.npool, "omp_threads": spec.omp_threads},
        "pseudos_copied": copy_pseudos,
        "files": sorted(files),
    }
    (dest / "pwgui.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return dest


def _unique(
    items: Iterable[tuple[PseudoInfo, str]],
) -> list[tuple[PseudoInfo, str]]:
    seen: dict[str, tuple[PseudoInfo, str]] = {}
    for info, digest in items:
        previous = seen.get(info.filename)
        if previous is not None and previous[1] != digest:
            raise ExportError(
                f"Two different pseudopotentials are both called {info.filename} "
                f"({previous[0].path} and {info.path}); rename one."
            )
        seen[info.filename] = (info, digest)
    return list(seen.values())


def _md5_of(md5s: dict[str, tuple[PseudoInfo, str]], info: PseudoInfo) -> str:
    for known, digest in md5s.values():
        if known.path == info.path:
            return digest
    return file_md5(info.path)


def load_deck(
    deck: str | Path, library: PseudoLibrary | None = None
) -> tuple[PwCalculation, RunSpec]:
    """Re-import a deck written by :func:`export_deck`.

    Pseudopotentials come from ``library``, or from the deck's own ``pseudo/`` directory; their
    md5 must match the recorded one.
    """
    deck = Path(deck)
    try:
        manifest = json.loads((deck / "pwgui.json").read_text())
    except FileNotFoundError:
        raise ExportError(f"{deck} has no pwgui.json: not a PWGui deck.") from None
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportError(f"{deck}/pwgui.json is unreadable ({exc}).") from None
    if (
        manifest.get("format") != DECK_FORMAT
        or manifest.get("format_version") != DECK_FORMAT_VERSION
    ):
        raise ExportError(
            f"{deck}/pwgui.json is format {manifest.get('format')!r} version "
            f"{manifest.get('format_version')!r}; this PWGui reads {DECK_FORMAT} "
            f"{DECK_FORMAT_VERSION}."
        )
    if library is None:
        library = PseudoLibrary([deck / DECK_PSEUDO_DIR])
        library.refresh()
    structure = Structure.from_dict(manifest["structure"])
    calc = PwCalculation.from_dict(manifest["calculation"], structure, library)
    if manifest.get("pseudos_copied"):
        calc = dataclasses.replace(calc, pseudo_dir=None)  # the library's directory
    run = manifest.get("run", {})
    spec = RunSpec(
        nprocs=int(run.get("nprocs", 1)),
        npool=run.get("npool"),
        omp_threads=int(run.get("omp_threads", 1)),
    )
    return calc, spec


__all__ = ["DECK_FORMAT", "ExportError", "export_deck", "load_deck"]
