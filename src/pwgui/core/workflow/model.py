# SPDX-License-Identifier: GPL-3.0-or-later
"""Workflows: a root pw.x calculation and a tree of steps that reuse its results.

A :class:`Step` says *what* to run (its kind and options) and which step it reads from. Its input
is rendered later (:mod:`pwgui.core.workflow.render`), at run time, from its parent's outputs:
after a relaxation, the SCF and everything below it use the relaxed structure. Variant steps
(M5) rerun the parent with changes (a strained cell, other cutoffs), and a workflow's
:class:`Study` says what fit reads them. A workflow is stored as JSON with a ``format``
number. That file is runtime data for the supervisor on this machine, so it keeps the
pseudopotential files' paths.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args

from pwgui.core.qe.options import STUDY_KINDS, StudyKind
from pwgui.core.qe.post import WANNIER_SEEDNAME
from pwgui.core.qe.pseudos import PseudoInfo
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.structure.model import Structure
from pwgui.errors import WorkflowError

#: version of :meth:`Workflow.to_dict` (2: variant steps and studies, M5;
#: 3: calculations of their own below others, M7)
WORKFLOW_FORMAT = 3
#: formats this version reads (each format only adds to the one before)
READ_FORMATS = frozenset({1, 2, 3})

StepKind = Literal[
    "pw",
    "scf",
    "calc",
    "variant",
    "final",
    "neb",
    "bands",
    "nscf",
    "dos",
    "projwfc",
    "pp",
    "hp",
    "w90pp",
    "pw2wan",
    "w90",
    "eps",
    "tdl",
    "eels",
    "tds",
    "bader",
    "btp2i",
    "btp2t",
    "ph",
    "q2r",
    "matdyn",
    "p2y",
    "yinit",
    "gw",
    "bse",
    "excitons",
    "epw",
    "mob",
    "a2f",
    "eliashberg",
    "environ",
]
STEP_KINDS: tuple[StepKind, ...] = get_args(StepKind)


#: executable of each step kind
PROGRAMS: Mapping[StepKind, str] = {
    "pw": "pw.x",  # the root calculation, as given
    "scf": "pw.x",  # an SCF on the parent's final structure (after a relaxation)
    # a calculation with settings of its own (option ``calculation``) on the parent's final
    # structure, from scratch: the steps of custom flows (core.workflow.flow, M7 WP4)
    "calc": "pw.x",
    "variant": "pw.x",  # the parent rerun with changes (core.workflow.variants), from scratch
    # a transition state (M6 WP5): the root's calculation on the other end of the path, whose
    # structure is in the step's options, then neb.x between the two final structures
    "final": "pw.x",
    "neb": "neb.x",
    "bands": "pw.x",
    "nscf": "pw.x",
    "dos": "dos.x",
    "projwfc": "projwfc.x",
    "pp": "pp.x",
    "hp": "hp.x",  # Hubbard U by linear response; writes its own files into the parent's outdir
    # Wannier90 (M5 WP7), below an ``nscf`` step on the full mesh: wannier90.x -pp, pw2wannier90.x
    # (reads the nscf's outdir), wannier90.x. Each runs in its own directory and gets its
    # predecessors' files copied in (core.workflow.render.RenderedStep.copy_files)
    "w90pp": "wannier90.x",
    "pw2wan": "pw2wannier90.x",
    "w90": "wannier90.x",
    "eps": "epsilon.x",  # optical spectra (M5 WP8), reads the nscf step's outdir
    # TDDFPT (M5 WP8): the Lanczos chain is written into the SCF's outdir, the spectrum reads it
    "tdl": "turbo_lanczos.x",
    "eels": "turbo_eels.x",
    "tds": "turbo_spectrum.x",
    "btp2i": "btp2",  # BoltzTraP2 (M5 WP10): interpolate the nscf run's bands, then integrate
    "btp2t": "btp2",
    # phonons (M6 WP1): ph.x writes its scratch into the SCF's outdir; q2r.x and matdyn.x read the
    # files of the step above in place
    "ph": "ph.x",
    "q2r": "q2r.x",
    "matdyn": "matdyn.x",
    # GW (M6 WP7): p2y converts an nscf run into Yambo's SAVE directory, yambo without an input
    # completes it (its setup), then runs read it in place
    "p2y": "p2y",
    "yinit": "yambo",
    "gw": "yambo",
    # excitons (M6 WP8): the Bethe-Salpeter equation on the gw step's databases, read in place,
    # then ypp's list of its solutions
    "bse": "yambo",
    "excitons": "ypp",
    # carrier mobility (M6 WP9): Wannier functions and electron-phonon coupling from the ph and
    # full-mesh nscf steps, then the Boltzmann equation of one carrier. They read links to earlier
    # steps' files (core.workflow.render.RenderedStep.links)
    "epw": "epw.x",
    "mob": "epw.x",
    # superconductivity (M6 WP13): the Eliashberg function from the epw step's coupling, then the
    # Eliashberg equations (option ``solve``: "tc" or "gap")
    "a2f": "epw.x",
    "eliashberg": "epw.x",
    # implicit solvent (M6 WP6): the parent's SCF with Environ's pw.x, in vacuum or in the solvent
    "environ": "pw-environ.x",
    "bader": "bader",  # Bader charges (M5 WP9) from the cubes of the steps above it
}
#: non-self-consistent pw.x runs: they read the parent's charge density and overwrite the
#: wavefunctions, so each starts from its own copy of the parent's outdir (decision D3). The other
#: post-processing programs read the parent's outdir in place.
STARTS_FROM_PARENT = frozenset({"bands", "nscf"})


#: runs with a converged density of their own, which the steps below read
SELF_CONSISTENT = frozenset({"pw", "scf", "calc"})


#: programs run with the arguments in the step's options
_WITH_ARGUMENTS = frozenset({"bader", "btp2i", "btp2t", "p2y", "yinit", "gw", "bse", "excitons"})


@dataclass(frozen=True)
class Step:
    """One run of a workflow. ``options`` are JSON values that the renderer reads (e.g.
    ``plot_num``, the path density). ``parent`` is None only for the root."""

    name: str
    kind: StepKind
    parent: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)

    @property
    def program(self) -> str:
        return PROGRAMS[self.kind]

    @property
    def input_name(self) -> str:
        if self.kind in ("w90pp", "w90"):
            return f"{WANNIER_SEEDNAME}.win"
        return f"{self.program.removesuffix('.x')}.in"

    @property
    def arguments(self) -> tuple[str, ...]:
        """Command-line arguments after the program's own (Wannier90 takes the seed name)."""
        if self.kind == "w90pp":
            return ("-pp", WANNIER_SEEDNAME)
        if self.kind == "w90":
            return (WANNIER_SEEDNAME,)
        if self.kind == "environ":
            return ("--environ",)
        if self.kind in _WITH_ARGUMENTS:
            return tuple(str(a) for a in self.options.get("arguments", ()))
        return ()

    @property
    def needs(self) -> tuple[str, ...]:
        """Steps besides the parent that must have finished before this one runs."""
        return tuple(str(n) for n in self.options.get("needs", ()))

    @property
    def done_marker(self) -> str | None:
        """What the program prints on success where it is not the program's usual marker."""
        return f"{WANNIER_SEEDNAME}.nnkp written" if self.kind == "w90pp" else None

    @property
    def output_name(self) -> str:
        return f"{self.program.removesuffix('.x')}.out"

    @property
    def error_name(self) -> str:
        return f"{self.program.removesuffix('.x')}.err"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "parent": self.parent,
            "options": dict(self.options),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Step:
        kind = data.get("kind")
        if kind not in STEP_KINDS:
            raise WorkflowError(f"Unknown step kind {kind!r} in step {data.get('name')!r}.")
        return cls(str(data["name"]), kind, data.get("parent"), dict(data.get("options") or {}))


@dataclass(frozen=True)
class Study:
    """What a workflow's variants are for: the fit that reads them (convergence scan, equation of
    state, elastic constants) and its options (JSON values)."""

    kind: StudyKind
    options: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "options": dict(self.options)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Study:
        kind = data.get("kind")
        if kind not in STUDY_KINDS:
            raise WorkflowError(f"Unknown study {kind!r}: use {', '.join(STUDY_KINDS)}.")
        return cls(kind, dict(data.get("options") or {}))


@dataclass(frozen=True, eq=False)
class Workflow:
    """A root calculation and its steps, parents before children (the order they run in), and
    for scans the :class:`Study` that reads the variants."""

    name: str
    root: PwCalculation
    steps: tuple[Step, ...]
    study: Study | None = None
    #: the custom flow it was planned from (core.workflow.flow, ``Flow.to_dict()``)
    flow: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        seen: set[str] = set()
        kinds: dict[str, StepKind] = {}
        for i, step in enumerate(self.steps):
            if not step.name or "/" in step.name or step.name.startswith("."):
                raise WorkflowError(f"Invalid step name {step.name!r}.")
            if step.name in seen:
                raise WorkflowError(f"Two steps are named {step.name!r}.")
            if (i == 0) != (step.parent is None):
                raise WorkflowError(
                    "The first step, and only it, is the root (it has no parent); "
                    f"step {step.name!r} breaks that."
                )
            if step.parent is not None and step.parent not in seen:
                raise WorkflowError(
                    f"Step {step.name!r} reads from {step.parent!r}, which does not come before it."
                )
            if i == 0 and step.kind != "pw":
                raise WorkflowError(f"The root step runs the calculation itself, not {step.kind}.")
            if step.kind == "variant" and PROGRAMS[kinds[str(step.parent)]] != "pw.x":
                raise WorkflowError(
                    f"Variant {step.name!r} reruns a pw.x calculation; its parent "
                    f"{step.parent!r} runs {PROGRAMS[kinds[str(step.parent)]]}."
                )
            if step.kind == "calc" and kinds[str(step.parent)] not in SELF_CONSISTENT:
                raise WorkflowError(
                    f"Calculation {step.name!r} starts from the structure of another one; its "
                    f"parent {step.parent!r} runs {PROGRAMS[kinds[str(step.parent)]]}."
                )
            kinds[step.name] = step.kind
            seen.add(step.name)

    def step(self, name: str) -> Step:
        for step in self.steps:
            if step.name == name:
                return step
        raise WorkflowError(f"No step {name!r} in workflow {self.name!r}.")

    @property
    def root_step(self) -> Step:
        return self.steps[0]

    def children(self, name: str) -> list[Step]:
        return [s for s in self.steps if s.parent == name]

    def descendants(self, name: str) -> list[Step]:
        """Every step below ``name``, in run order."""
        below = {name}
        out: list[Step] = []
        for step in self.steps:
            if step.parent in below:
                below.add(step.name)
                out.append(step)
        return out

    def ancestors(self, name: str) -> Iterator[Step]:
        step = self.step(name)
        while step.parent is not None:
            step = self.step(step.parent)
            yield step

    def source(self, name: str) -> Step:
        """The calculation (the root or a ``calc`` step) that step ``name`` belongs to: itself, or
        the closest one above it, whose settings it was planned with."""
        step = self.step(name)
        while step.kind not in ("pw", "calc") and step.parent is not None:
            step = self.step(step.parent)
        return step

    def calculation_of(self, name: str) -> PwCalculation:
        """The settings of :meth:`source`, on the root's structure."""
        source = self.source(name)
        if source.kind == "pw":
            return self.root
        return self.root.with_settings(source.options["calculation"])

    def variants(self) -> list[Step]:
        """The variant steps, in run order."""
        return [s for s in self.steps if s.kind == "variant"]

    # ------------------------------------------------------------------ serialization
    def recipe(self) -> dict[str, Any]:
        """The workflow without its root calculation: name, steps and study. Projects and decks
        keep the root apart (as :meth:`PwCalculation.to_dict`, pseudopotentials by md5)."""
        out: dict[str, Any] = {
            "format": WORKFLOW_FORMAT,
            "name": self.name,
            "steps": [s.to_dict() for s in self.steps],
        }
        if self.study is not None:
            out["study"] = self.study.to_dict()
        if self.flow is not None:
            out["flow"] = dict(self.flow)
        return out

    @classmethod
    def from_recipe(cls, data: Mapping[str, Any], root: PwCalculation) -> Workflow:
        """Inverse of :meth:`recipe`, around a root calculation loaded separately."""
        _check_format(data)
        steps = tuple(Step.from_dict(s) for s in data["steps"])
        return cls(str(data.get("name", "")), root, steps, _study(data), data.get("flow"))

    def to_dict(self) -> dict[str, Any]:
        root = self.root
        out = {
            "format": WORKFLOW_FORMAT,
            "name": self.name,
            "root": {
                "calculation": root.to_dict(),
                "structure": root.structure.to_dict(),
                "pseudos": {kind: info.to_json() for kind, info in sorted(root.pseudos.items())},
            },
            "steps": [s.to_dict() for s in self.steps],
        }
        if self.study is not None:
            out["study"] = self.study.to_dict()
        if self.flow is not None:
            out["flow"] = dict(self.flow)
        return out

    @classmethod
    def load(cls, path: Path) -> Workflow:
        """The workflow of a job directory's ``workflow.json``. A cluster job names its
        pseudopotentials relative to that directory; they are found there."""
        data = json.loads(path.read_text())
        for info in data["root"]["pseudos"].values():
            info["path"] = str(path.parent / info["path"])  # an absolute path stays as it is
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Workflow:
        """Inverse of :meth:`to_dict`. The pseudopotential files must still have the md5 they
        had when the workflow was written."""
        _check_format(data)
        root = data["root"]
        structure = Structure.from_dict(root["structure"])
        pseudos = {k: PseudoInfo.from_json(v) for k, v in root["pseudos"].items()}
        calc = PwCalculation.from_dict(root["calculation"], structure, pseudos)
        steps = tuple(Step.from_dict(s) for s in data["steps"])
        return cls(str(data.get("name", "")), calc, steps, _study(data), data.get("flow"))


def _study(data: Mapping[str, Any]) -> Study | None:
    study = data.get("study")
    return None if study is None else Study.from_dict(study)


def _check_format(data: Mapping[str, Any]) -> None:
    if data.get("format") not in READ_FORMATS:
        raise WorkflowError(
            f"Unsupported workflow format {data.get('format')!r} (expected "
            f"{WORKFLOW_FORMAT}); it was written by another PWGui version."
        )


__all__ = [
    "PROGRAMS",
    "READ_FORMATS",
    "SELF_CONSISTENT",
    "STARTS_FROM_PARENT",
    "STEP_KINDS",
    "STUDY_KINDS",
    "WORKFLOW_FORMAT",
    "Step",
    "StepKind",
    "Study",
    "StudyKind",
    "Workflow",
]
