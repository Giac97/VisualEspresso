# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable pw.x input decks ("use elsewhere").

A deck is a directory with ``pw.in``, the pseudopotentials (copied by default), the structure,
``run.sh`` (runs unchanged on this machine; overridable with ``PW``/``MPIRUN``/``NP``/``NK``), a
Slurm template, a README and ``pwgui.json`` (machine-readable, re-importable with
:func:`load_deck`).

A workflow deck (:func:`export_workflow_deck`) holds every step's input in ``steps/<name>/``,
rendered at export, and a ``run.sh`` that runs them in order as the supervisor does: bands and
nscf steps start from a copy of their parent's outdir without wavefunctions, and a failed step
skips its descendants. ``pwgui.json`` says ``"kind": "workflow"`` (:func:`load_workflow_deck`).
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import re
import shlex
import shutil
import string
from collections.abc import Iterable, Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pwgui import __version__
from pwgui.config import Config
from pwgui.core.codes.registry import file_name
from pwgui.core.qe.pseudos import PseudoInfo, PseudoLibrary, file_md5
from pwgui.core.qe.pw_input import DEFAULT_OUTDIR, PwCalculation
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.io import write_structure
from pwgui.core.structure.model import Structure
from pwgui.errors import PwguiError, ValidationError

if TYPE_CHECKING:
    from pwgui.core.workflow.model import Workflow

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
    _check_destination(dest, overwrite)
    pseudo_dir = Path(".") / DECK_PSEUDO_DIR if copy_pseudos else calc.resolved_pseudo_dir()
    deck_calc = dataclasses.replace(calc, pseudo_dir=pseudo_dir)
    text = deck_calc.to_text(force=force)  # validates (ValidationError on errors)

    dest.mkdir(parents=True, exist_ok=True)
    files: list[str] = ["pw.in"]
    (dest / "pw.in").write_text(text)
    md5s = {kind: (info, file_md5(info.path)) for kind, info in calc.pseudos.items()}
    if copy_pseudos:
        files += _copy_pseudos(md5s, dest)
    s = calc.structure
    files += _write_structures(s, dest)

    label = name or s.label or s.formula
    values = _values(label, deck_calc, cfg, spec)
    exe = cfg.find_executable("pw.x")
    pw = str(exe) if exe is not None else "pw.x"
    values.update(pw=shlex.quote(pw), pw_text=pw)
    if "local" in scripts:
        path = dest / "run.sh"
        path.write_text(_template("run.sh").substitute(values))
        path.chmod(0o755)
        files.append("run.sh")
    if "slurm" in scripts:
        (dest / "job.slurm").write_text(_template("job.slurm").substitute(values))
        files.append("job.slurm")

    readme = _template("README.txt").substitute(
        values, **_pseudo_text(md5s, copy_pseudos, "'./pseudo'", pseudo_dir, "pw.in")
    )
    (dest / "README.txt").write_text(readme)
    files.append("README.txt")

    files.append("pwgui.json")
    manifest = _manifest(label, values["date"], deck_calc, md5s, spec, copy_pseudos, files)
    (dest / "pwgui.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return dest


def export_workflow_deck(
    workflow: Workflow,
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
    """Write a deck of every step of ``workflow`` into ``dest`` and return it.

    The steps are rendered now, so a workflow whose steps need a relaxation's final structure
    is refused (ExportError). Raises ValidationError when a step has error-level issues,
    unless ``force``."""
    from pwgui.core.run.workflow import STEPS_DIR
    from pwgui.core.workflow.render import GW_KINDS, KPATH_FILE, WANNIER_KINDS, render_all

    # the comparison with the DFT bands runs at Wannier90's interpolation points, which exist
    # only after it ran: PWGui adds that step when it runs the workflow, a deck leaves it out
    workflow = dataclasses.replace(
        workflow, steps=tuple(s for s in workflow.steps if not s.options.get("wannier_compare"))
    )

    dest = Path(dest)
    spec = run_spec or RunSpec()
    cfg = config or Config()
    waiting = render_all(workflow)
    if any(r.provisional and r.step.kind in WANNIER_KINDS for r in waiting.values()):
        raise ExportError(
            "The Wannier90 steps of this workflow need the Fermi energy of the SCF run (SCDM "
            "'erfc' projections) or a relaxed structure, which a deck cannot know before it "
            "runs. Use the 'isolated' or 'projections' mode, or run the workflow in PWGui."
        )
    if any(r.provisional and r.step.kind in GW_KINDS for r in waiting.values()) and not any(
        r.provisional and r.step.program == "pw.x" for r in waiting.values()
    ):
        raise ExportError(
            "The GW steps of this workflow need the magnetization of the SCF run: it says how many "
            "bands each spin fills. Set tot_magnetization (0 for an antiferromagnet), or run the "
            "workflow in PWGui."
        )
    if any(r.provisional for r in waiting.values()):
        raise ExportError(
            f"Workflow {workflow.name!r} starts with a relaxation: its later steps need the "
            "relaxed structure, which is only known after the run. Export after the "
            "relaxation, or export the SCF and its properties from its final structure."
        )
    _check_destination(dest, overwrite)
    calc = workflow.root
    # steps run in steps/<name>/: the copied pseudopotentials are two levels up
    pseudo_dir = Path("..") / ".." / DECK_PSEUDO_DIR if copy_pseudos else calc.resolved_pseudo_dir()
    deck_calc = dataclasses.replace(calc, pseudo_dir=pseudo_dir)
    deck_workflow = dataclasses.replace(workflow, root=deck_calc)
    rendered = render_all(deck_workflow)
    errors = [(n, i) for n, r in rendered.items() for i in r.issues if i.level == "error"]
    if errors and not force:
        summary = "; ".join(f"{n}: {i.message}" for n, i in errors[:3])
        raise ValidationError(f"The workflow has errors: {summary}", [i for _, i in errors])
    missing = [n for n, r in rendered.items() if r.text is None]
    if missing:
        raise ExportError(f"No input can be written for step(s) {', '.join(missing)}.")

    dest.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    for step in workflow.steps:
        stepdir = dest / STEPS_DIR / step.name
        stepdir.mkdir(parents=True, exist_ok=True)
        (stepdir / step.input_name).write_text(str(rendered[step.name].text))
        files.append(f"{STEPS_DIR}/{step.name}/{step.input_name}")
        for filename, content in rendered[step.name].files:
            (stepdir / filename).write_text(content)
            files.append(f"{STEPS_DIR}/{step.name}/{filename}")
        band_path = rendered[step.name].kpath
        if band_path is not None:  # the band path, for plots of the results
            (stepdir / KPATH_FILE).write_text(json.dumps(band_path.to_dict()) + "\n")
            files.append(f"{STEPS_DIR}/{step.name}/{KPATH_FILE}")
    md5s = {kind: (info, file_md5(info.path)) for kind, info in calc.pseudos.items()}
    if copy_pseudos:
        files += _copy_pseudos(md5s, dest)
    files += _write_structures(calc.structure, dest)

    label = name or workflow.name or calc.structure.label or calc.structure.formula
    values = _values(label, deck_calc, cfg, spec)
    programs = list(dict.fromkeys(step.program for step in workflow.steps))
    values.update(_program_values(programs, cfg))
    values["steps"] = _workflow_steps(deck_workflow, rendered)
    if "local" in scripts:
        path = dest / "run.sh"
        path.write_text(_template("run_workflow.sh").substitute(values))
        path.chmod(0o755)
        files.append("run.sh")
    if "slurm" in scripts:
        (dest / "job.slurm").write_text(_template("job_workflow.slurm").substitute(values))
        files.append("job.slurm")

    title = f'Workflow deck "{label}"'
    step_table = "\n".join(
        f"  {s.name:<10} {s.program:<10} {s.kind:<8} "
        + (f"reads from {s.parent}" if s.parent else "the root calculation")
        for s in workflow.steps
    )
    readme = _template("README_workflow.txt").substitute(
        values,
        underline="=" * len(title),
        step_table=step_table,
        slurm_line=(
            "  job.slurm        Slurm template:      edit the lines marked EDIT, then  "
            "sbatch job.slurm"
            if "slurm" in scripts
            else ""
        ),
        **_pseudo_text(
            md5s, copy_pseudos, "'../../pseudo' in each step", pseudo_dir, "the pw.x inputs"
        ),
    )
    (dest / "README.txt").write_text(readme)
    files.append("README.txt")

    files.append("pwgui.json")
    manifest = _manifest(label, values["date"], deck_calc, md5s, spec, copy_pseudos, files)
    manifest["kind"] = "workflow"
    manifest["workflow"] = deck_workflow.recipe()
    (dest / "pwgui.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return dest


def _program_var(program: str) -> str:
    return program.removesuffix(".x").replace("-", "_").upper()


def _launcher_var(program: str) -> str:
    from pwgui.core.codes.registry import program as program_rules

    return f"{program_rules(program).code.upper()}_MPIRUN"


def _program_values(programs: Sequence[str], cfg: Config) -> dict[str, str]:
    """run.sh's program variables, with a check that each program is there, and the README's
    and Slurm script's views of them."""
    from pwgui.core.codes.registry import CODES
    from pwgui.core.codes.registry import program as program_rules

    exe = cfg.find_executable("pw.x")
    bindir = str(exe.parent) if exe is not None else ""
    # BIN=${BIN-dir} keeps an empty BIN (programs from PATH); PW=${PW:-${BIN:+$BIN/}pw.x}.
    # A program found elsewhere (another code's directory) defaults to its own path.
    lines = [f"BIN=${{BIN-{shlex.quote(bindir)}}}" if bindir else "BIN=${BIN-}"]
    readme = [f"  BIN={bindir or '(empty: programs from PATH)'}"]
    for p in programs:
        found = cfg.find_executable(p)
        elsewhere = found is not None and str(found.parent) != bindir
        default = shlex.quote(str(found)) if elsewhere else f"${{BIN:+$BIN/}}{file_name(p)}"
        lines.append(f"{_program_var(p)}=${{{_program_var(p)}:-{default}}}")
        readme.append(f"  {_program_var(p)}={found if elsewhere else f'$BIN/{file_name(p)}'}")
    own = {c.name for c in CODES.values() if c.own_mpi}
    for p in programs:
        code = program_rules(p).code
        if program_rules(p).mpi and code in own:
            # its own MPI library's launcher, unless MPIRUN says what this machine uses
            launcher = cfg.launcher_for(p)
            default = shlex.quote(launcher[0]) if launcher else "mpirun"
            var = _launcher_var(p)
            lines.append(f"{var}=${{{var}:-${{MPIRUN:-{default}}}}}")
            readme.append(f"  {var}={launcher[0] if launcher else 'mpirun'}")
    names = ", ".join(_program_var(p) for p in programs)
    lines += [
        "for exe in " + " ".join(f'"${_program_var(p)}"' for p in programs) + "; do",
        '    if ! command -v "$exe" > /dev/null 2>&1; then',
        f"        echo \"run.sh: $exe not found: set BIN to the programs' directory or {names} "
        'to each program" >&2',
        "        exit 1",
        "    fi",
        "done",
    ]
    serial = [p for p in programs if not program_rules(p).mpi]
    return {
        "programs": "\n".join(lines),
        "program_lines": "\n".join(readme),
        "program_names": " ".join(f"{_program_var(p)}={file_name(p)}" for p in programs),
        "serial_note": f" On one process: {', '.join(serial)}." if serial else "",
    }


def _workflow_steps(workflow: Workflow, rendered: Mapping[str, Any]) -> str:
    """The body of a workflow's run.sh: one block per step, in run order, each run as its
    program's convention says (core.codes.registry)."""
    from pwgui.core.codes.registry import CODES
    from pwgui.core.codes.registry import program as program_rules

    q = shlex.quote
    index = {s.name: i for i, s in enumerate(workflow.steps)}
    blocks: list[str] = []
    for i, step in enumerate(workflow.steps):
        rules = program_rules(step.program)
        arguments = [
            *step.arguments,
            *([rules.input_flag, step.input_name] if rules.input_flag else []),
        ]
        fields = [
            "run_step",
            q(step.name),
            f'"${_program_var(step.program)}"',
            q(step.output_name),
            "1" if rules.mpi else "0",
            "1" if rules.pools else "0",
            q(step.done_marker or rules.done_marker or ""),
            q(rules.log or ""),
            q(" ".join(rules.fail_files)),
            *(q(a) for a in arguments),
        ]
        run = " ".join(fields)
        if rules.mpi and CODES[rules.code].own_mpi:
            run = f'MPIRUN="${_launcher_var(step.program)}" {run}'
        r = rendered[step.name]
        if r.copy_from is not None and r.calculation is not None:
            outdir = str(r.calculation.get("control", "outdir", DEFAULT_OUTDIR))
            run = f"copy_outdir {q(r.copy_from)} {q(step.name)} {q(outdir)} && {run}"
        for source, filename in r.copy_files:  # Wannier90 steps read their predecessors' files
            src, dst = f"steps/{source}/{filename}", f"steps/{step.name}/{filename}"
            run = f"cp {q(src)} {q(dst)} && {run}"
        what = f"# {step.name}: {step.program} ({step.kind})"
        if step.parent is None:
            blocks.append(f"{what}\nok{i}=0\nif {run}; then ok{i}=1; else failed=1; fi")
            continue
        j = index[step.parent]
        blocks.append(
            f"{what}, reads from {step.parent}\n"
            f"ok{i}=0\n"
            f'if [ "$ok{j}" = 1 ]; then\n'
            f"    if {run}; then ok{i}=1; else failed=1; fi\n"
            f"else\n"
            f"    skip {q(step.name)} {q(step.parent)}; failed=1\n"
            f"fi"
        )
    return "\n\n".join(blocks)


def _check_destination(dest: Path, overwrite: bool) -> None:
    if dest.exists() and not dest.is_dir():
        raise ExportError(f"{dest} exists and is not a directory.")
    if dest.is_dir() and any(dest.iterdir()) and not overwrite:
        raise ExportError(
            f"{dest} is not empty. Choose an empty or new directory, or allow overwriting."
        )


def _copy_pseudos(md5s: dict[str, tuple[PseudoInfo, str]], dest: Path) -> list[str]:
    target = dest / DECK_PSEUDO_DIR
    target.mkdir(exist_ok=True)
    files = []
    for info, _digest in _unique(md5s.values()):
        try:
            shutil.copy2(info.path, target / info.filename)
        except OSError as exc:
            raise ExportError(f"Cannot copy {info.path}: {exc.strerror or exc}.") from exc
        files.append(f"{DECK_PSEUDO_DIR}/{info.filename}")
    return files


def _write_structures(s: Structure, dest: Path) -> list[str]:
    files = []
    write_structure(s, dest / "structure.extxyz")
    try:
        write_structure(s, dest / "structure.cif", format="cif")
        files.append("structure.cif")
    except Exception:  # CIF is a convenience; extxyz and pwgui.json are lossless
        (dest / "structure.cif").unlink(missing_ok=True)
    files.append("structure.extxyz")
    return files


def _values(label: str, calc: PwCalculation, cfg: Config, spec: RunSpec) -> dict[str, Any]:
    """Template values shared by the run scripts and the README."""
    mpirun = cfg.mpirun or "mpirun"
    npool = spec.npool or 1
    return {
        "name": label.replace("\n", " "),
        "job_name": re.sub(r"[^A-Za-z0-9._-]+", "_", label)[:40] or "pw",
        "pwgui_version": __version__,
        "date": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "qe_version": calc.schema.qe_version,
        "mpirun": shlex.quote(mpirun),
        "mpirun_text": mpirun + ("" if cfg.mpirun else "  (not configured: from PATH)"),
        "nprocs": spec.nprocs,
        "npool": npool,
        "omp_threads": spec.omp_threads,
        "pool_args": f"-nk {npool} " if npool > 1 else "",
    }


def _pseudo_text(
    md5s: dict[str, tuple[PseudoInfo, str]],
    copied: bool,
    where: str,
    pseudo_dir: Path | None,
    inputs: str,
) -> dict[str, str]:
    table = "\n".join(
        f"  {kind:<4} {info.filename:<40} {digest}" for kind, (info, digest) in md5s.items()
    )
    if copied:
        line = f"  {DECK_PSEUDO_DIR}/          the pseudopotential files (pseudo_dir = {where})"
        note = ""
    else:
        line = f"  (pseudopotentials not copied: pseudo_dir = '{pseudo_dir}')"
        note = (
            "\nThe pseudopotentials were NOT copied. On another machine, put the files listed "
            "above in one directory, check their md5 sums (md5sum *.UPF), and change pseudo_dir "
            f"in {inputs}."
        )
    return {"pseudo_line": line, "pseudo_table": table, "pseudo_note": note}


def _manifest(
    label: str,
    date: str,
    calc: PwCalculation,
    md5s: dict[str, tuple[PseudoInfo, str]],
    spec: RunSpec,
    copied: bool,
    files: list[str],
) -> dict[str, Any]:
    return {
        "format": DECK_FORMAT,
        "format_version": DECK_FORMAT_VERSION,
        "pwgui_version": __version__,
        "created": date,
        "name": label,
        "qe_schema_version": calc.schema.qe_version,
        "structure": calc.structure.to_dict(),
        "calculation": calc.to_dict(md5=lambda info: _md5_of(md5s, info)),
        "run": {"nprocs": spec.nprocs, "npool": spec.npool, "omp_threads": spec.omp_threads},
        "pseudos_copied": copied,
        "files": sorted(files),
    }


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
    manifest = _read_manifest(deck)
    if manifest.get("kind") == "workflow":
        raise ExportError(
            f"{deck} holds a workflow, not a single calculation: load it with load_workflow_deck()."
        )
    return _deck_calculation(Path(deck), manifest, library)


def load_workflow_deck(
    deck: str | Path, library: PseudoLibrary | None = None
) -> tuple[Workflow, RunSpec]:
    """Re-import a deck written by :func:`export_workflow_deck` (pseudopotentials as in
    :func:`load_deck`)."""
    from pwgui.core.workflow.model import Workflow

    manifest = _read_manifest(deck)
    if manifest.get("kind") != "workflow":
        raise ExportError(f"{deck} holds a single calculation: load it with load_deck().")
    calc, spec = _deck_calculation(Path(deck), manifest, library)
    return Workflow.from_recipe(manifest["workflow"], calc), spec


def _read_manifest(deck: str | Path) -> dict[str, Any]:
    deck = Path(deck)
    try:
        manifest: dict[str, Any] = json.loads((deck / "pwgui.json").read_text())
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
    return manifest


def _deck_calculation(
    deck: Path, manifest: dict[str, Any], library: PseudoLibrary | None
) -> tuple[PwCalculation, RunSpec]:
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


__all__ = [
    "DECK_FORMAT",
    "ExportError",
    "export_deck",
    "export_workflow_deck",
    "load_deck",
    "load_workflow_deck",
]
