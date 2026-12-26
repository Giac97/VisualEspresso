# SPDX-License-Identifier: GPL-3.0-or-later
"""A workflow step's input, from its recipe and its parent's outputs.

The supervisor renders each step just before it runs, with the final structures of the steps
that finished (``structures``). Before submitting, :func:`render_all` renders every step with
the structures known then (the root's), which validates the whole workflow and gives the inputs
for previews. The two differ only below a relaxation, whose final structure is known at run time.
"""

from __future__ import annotations

import contextlib
import dataclasses
import posixpath
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe import (
    bader,
    bse,
    environ,
    epw,
    fermi,
    gw,
    neb,
    optics,
    phonon,
    supercond,
    tddfpt,
    transport,
    vibrations,
    wannier,
)
from pwgui.core.qe.hp import DEFAULT_CONV_THR_CHI, DEFAULT_Q_SPACING, hp_parameters
from pwgui.core.qe.kpath import KPath, KPathError, kpath, kpath_issues
from pwgui.core.qe.options import (
    MD_CALCULATIONS,
    RELAX_CALCULATIONS,
    NebOptions,
    PostOptions,
    bands_with_empty,
    build_bands,
    build_nscf,
    occupied_bands,
)
from pwgui.core.qe.post import WANNIER_SEEDNAME, NamelistInput, work_function_issues
from pwgui.core.qe.pw_input import DEFAULT_OUTDIR, DEFAULT_PREFIX, PwCalculation
from pwgui.core.qe.results import read_pw_xml
from pwgui.core.qe.validate import Issue, has_errors
from pwgui.core.structure.model import Structure
from pwgui.core.structure.path import interpolate, match_final
from pwgui.core.workflow.model import SELF_CONSISTENT, STARTS_FROM_PARENT, Step, Workflow
from pwgui.core.workflow.variants import variant_calculation
from pwgui.errors import WorkflowError
from pwgui.units import RY_EV

#: the band path of a bands step (KPath.to_dict), next to its input: plots use its distances and
#: labels instead of reading the points back from QE
KPATH_FILE = "kpath.json"
#: the steps that run Wannier90 or pw2wannier90.x
WANNIER_KINDS = frozenset({"w90pp", "pw2wan", "w90"})
TDDFPT_KINDS = frozenset({"tdl", "eels", "tds"})
PHONON_KINDS = frozenset({"ph", "q2r", "matdyn"})
EPW_KINDS = frozenset({"epw", "mob", "a2f", "eliashberg"})
GW_KINDS = frozenset({"p2y", "yinit", "gw", "bse", "excitons"})
#: control variables of a relaxation that an SCF does not use
_RELAX_ONLY_CONTROL = frozenset({"forc_conv_thr", "etot_conv_thr", "nstep", "dt"})


def _coupling_issues(scf: PwCalculation, step: Step) -> list[Issue]:
    """What stops the EPW steps of the property ``step`` belongs to."""
    post = _post(step.options)
    if step.options.get("superconductivity"):
        return supercond.supercond_issues(scf, post)
    return epw.mobility_issues(scf, post)


@dataclass(frozen=True, eq=False)
class RenderedStep:
    """A step's input text, its issues, and what its directory starts with."""

    step: Step
    text: str | None  # None when no input can be written (the issues say why)
    issues: tuple[Issue, ...]
    copy_from: str | None  # the step whose outdir is copied into this step's directory first
    calculation: PwCalculation | None = None  # for pw.x steps
    kpath: KPath | None = None  # for band paths: written next to the input as KPATH_FILE
    #: rendered before a relaxation's final structure exists: at run time the input is
    #: written again on that structure
    provisional: bool = False
    #: (step, file name): files of earlier steps copied into this step's directory first
    copy_files: tuple[tuple[str, str], ...] = ()
    #: (file or directory, name in the step's directory): links to earlier steps' files, both
    #: relative (to the steps directory and to the step's own)
    links: tuple[tuple[str, str], ...] = ()
    #: (name, text): files beside the input that the program reads by their names
    files: tuple[tuple[str, str], ...] = ()
    #: ph.x continues the unfinished run in this outdir (relative to the step's directory)
    recovers: str | None = None
    #: why there is nothing for the step to compute (known once the steps above it ran): it is then
    #: left out, and the workflow is complete without it
    unneeded: str = ""

    @property
    def ok(self) -> bool:
        return self.text is not None and not has_errors(self.issues)


def scf_after(relaxed: PwCalculation, structure: Structure) -> PwCalculation:
    """An SCF of ``relaxed``'s settings on its final ``structure`` (no &IONS/&CELL)."""
    params = relaxed.params()
    control = {k: v for k, v in params.get("control", {}).items() if k not in _RELAX_ONLY_CONTROL}
    control["calculation"] = "scf"
    params = {nl: v for nl, v in params.items() if nl not in ("ions", "cell")}
    params["control"] = control
    return dataclasses.replace(relaxed, structure=structure, parameters=params)


def moves_atoms(workflow: Workflow, name: str) -> bool:
    """Whether step ``name`` ends on another structure than it started with (a relaxation, or a
    variant that relaxes its ions): its children need its final structure."""
    step = workflow.step(name)
    if step.kind in ("pw", "final"):
        calculation = str(workflow.root.get("control", "calculation", "scf"))
        return calculation in RELAX_CALCULATIONS | MD_CALCULATIONS
    if step.kind == "calc":
        calculation = str(workflow.calculation_of(name).get("control", "calculation", "scf"))
        return calculation in RELAX_CALCULATIONS | MD_CALCULATIONS
    if step.kind == "variant":
        return bool(step.options.get("relax_ions"))
    return False


def step_options(step: Step) -> PostOptions:
    """The settings a step runs with."""
    return _post(step.options)


def _post(options: Mapping[str, Any]) -> PostOptions:
    fields = {f.name for f in dataclasses.fields(PostOptions)}
    return PostOptions(**{k: v for k, v in options.items() if k in fields})


class _Renderer:
    def __init__(
        self,
        workflow: Workflow,
        structures: Mapping[str, Structure],
        fermi: Mapping[str, float] | None = None,
        steps_dir: Path | None = None,
    ) -> None:
        self.steps_dir = steps_dir  # where finished steps' files are (None: planning)
        self.workflow = workflow
        self.structures = structures
        self.fermi = fermi or {}
        self._calcs: dict[str, PwCalculation] = {}
        self._paths: dict[str, KPath] = {}

    def calculation(self, name: str) -> PwCalculation:
        """The pw.x calculation of a pw.x step (raises KPathError for an impossible path)."""
        if name in self._calcs:
            return self._calcs[name]
        step = self.workflow.step(name)
        if step.kind == "pw":
            calc = self.workflow.root
        else:
            if step.parent is None:
                raise WorkflowError(f"Step {name!r} has no parent to read from.")
            parent = self.calculation(step.parent)
            if step.kind == "scf":
                calc = scf_after(parent, self.structures.get(step.parent, parent.structure))
            elif step.kind == "final":
                end = Structure.from_dict(step.options["structure"])
                calc = dataclasses.replace(self.workflow.root, structure=end)
            elif step.kind == "calc":
                structure = parent.structure
                if moves_atoms(self.workflow, step.parent):
                    structure = self.structures.get(step.parent, structure)
                calc = dataclasses.replace(self.workflow.calculation_of(name), structure=structure)
            elif step.kind == "variant":
                # a parent that keeps its atoms: its exact input, not the XML's copy in bohr
                structure = parent.structure
                if moves_atoms(self.workflow, step.parent):
                    structure = self.structures.get(step.parent, structure)
                calc = variant_calculation(parent, structure, step.options)
            elif step.kind == "bands" and step.options.get("wannier_compare"):
                calc = self._compare_calculation(step, parent)
            elif step.kind == "bands":
                post = _post(step.options)
                path = kpath(parent.structure, post.path_density, post.path)
                self._paths[name] = path
                if step.options.get("gw"):  # as many bands as are corrected
                    top = gw.band_range(self._counted(step.parent)[0], post)[1]
                    post = dataclasses.replace(post, nbnd=max(top, bands_with_empty(parent)))
                calc = build_bands(parent, path.to_klist(), post)
            elif step.kind == "nscf" and step.options.get("transport"):
                calc = transport.nscf_for(parent, _post(step.options))
            elif step.kind == "nscf" and step.options.get("fermi"):
                calc = fermi.nscf_for(parent, _post(step.options))
            elif step.kind == "nscf" and step.options.get("optics"):
                calc = optics.nscf_for(parent, _post(step.options))
            elif step.kind == "nscf" and step.options.get("gw"):
                counted, _ = self._counted(step.parent)
                calc = gw.nscf_for(counted, _post(step.options))
            elif step.kind == "nscf" and step.options.get("epw"):
                setup, _ = epw.epw_setup(parent, _post(step.options))
                if setup is None:
                    raise WorkflowError(f"Step {name!r}: the Wannier functions cannot be set up.")
                calc = epw.nscf_for(parent, setup)
            elif step.kind == "nscf" and step.options.get("wannier"):
                setup, _ = wannier.wannier_setup(parent, _post(step.options))
                if setup is None:
                    raise WorkflowError(f"Step {name!r}: Wannier90 cannot be set up.")
                calc = wannier.nscf_for(parent, setup)
            elif step.kind == "nscf":
                calc = build_nscf(parent, _post(step.options))
            elif step.kind == "environ":
                relax = bool(step.options.get("solvent_relax"))  # both runs, or neither
                fmax = self.workflow.calculation_of(name).get("control", "forc_conv_thr")
                calc = environ.solvated(parent, relax, float(fmax) if fmax else None)
            else:
                raise WorkflowError(f"Step {name!r} ({step.kind}) does not run pw.x.")
        self._calcs[name] = calc
        return calc

    def _compare_points(self) -> NDArray[np.float64] | None:
        """Wannier90's interpolation points, once its step has run."""
        if self.steps_dir is None:
            return None
        try:
            return wannier.read_band_kpoints(self.steps_dir / "w90" / wannier.BAND_KPOINTS)
        except wannier.WannierError:
            return None

    def _compare_calculation(self, step: Step, parent: PwCalculation) -> PwCalculation:
        setup, _ = wannier.wannier_setup(parent, _post(step.options))
        if setup is None:
            raise WorkflowError(f"Step {step.name!r}: Wannier90 cannot be set up.")
        points = self._compare_points()
        if points is None:  # before Wannier90 ran: a placeholder of the right kind
            points = np.zeros((1, 3))
        return wannier.compare_nscf(parent, setup, points)

    def render(self, name: str) -> RenderedStep:
        step = self.workflow.step(name)
        if step.kind in WANNIER_KINDS:
            rendered = self._render_wannier(step)
        elif step.kind == "eps":
            rendered = self._render_epsilon(step)
        elif step.kind == "bader":
            rendered = self._render_bader(step)
        elif step.kind in ("btp2i", "btp2t"):
            rendered = self._render_btp2(step)
        elif step.kind in TDDFPT_KINDS:
            rendered = self._render_tddfpt(step)
        elif step.kind in PHONON_KINDS:
            rendered = self._render_phonon(step)
        elif step.kind in EPW_KINDS:
            rendered = self._render_epw(step)
        elif step.kind in GW_KINDS:
            rendered = self._render_gw(step)
        elif step.kind == "neb":
            rendered = self._render_neb(step)
        elif step.kind == "environ":
            rendered = self._render_environ(step)
        elif step.kind == "projwfc" and step.options.get("wannier"):
            try:
                rendered = self._render_post(step)
            except WorkflowError as exc:  # the nscf above it cannot be set up: it says why
                issue = Issue("error", "wannier.invalid", str(exc), "wannier")
                rendered = RenderedStep(step, None, (issue,), None)
        else:
            rendered = self._render_pw(step) if step.program == "pw.x" else self._render_post(step)
        chain = [step, *self.workflow.ancestors(name)]
        waiting = any(self._needs_final_structure(s) for s in chain) or (
            step.kind == "bands"
            and bool(step.options.get("wannier_compare"))
            and self._compare_points() is None
        )
        return dataclasses.replace(rendered, provisional=waiting) if waiting else rendered

    def _needs_final_structure(self, step: Step) -> bool:
        """Whether ``step`` reads a final structure that is not known yet: an SCF below a
        relaxation, or a variant of a relaxation (a variant of an SCF uses its input structure)."""
        if step.parent is None or step.parent in self.structures:
            return False
        if step.kind == "scf":
            return True
        if step.kind in ("variant", "calc"):
            return moves_atoms(self.workflow, step.parent)
        if step.kind == "neb":
            root = self.workflow.root_step.name
            return moves_atoms(self.workflow, root)
        return False

    def _render_neb(self, step: Step) -> RenderedStep:
        """neb.x between the final structures of the root and of the ``final`` step above."""
        root, end = self.workflow.root_step.name, str(step.parent)
        options = NebOptions.from_mapping(step.options)
        first, last = self.workflow.root.structure, self.calculation(end).structure
        # a pw.x result knows neither constraints nor moments: only its positions are taken
        relaxed = moves_atoms(self.workflow, root)
        if relaxed and root in self.structures:
            first = first.replace(op="relaxed", positions=self.structures[root].positions)
        if relaxed and end in self.structures:
            last = last.replace(op="relaxed", positions=self.structures[end].positions)
        last = match_final(first, last, keep_order=True)  # nearest images; the order is known
        calc = scf_after(self.workflow.root, first)
        path = None
        if options.images >= neb.MIN_IMAGES:
            path = interpolate(first, last, options.images, options.interpolation)
        issues = neb.neb_issues(calc, path, options)
        if path is None or has_errors(issues):
            return RenderedStep(step, None, tuple(issues), None)
        done = None
        if self.steps_dir is not None:
            prefix = str(calc.get("control", "prefix", DEFAULT_PREFIX))
            restart = self.steps_dir / step.name / f"{prefix}.path"
            done = neb.resumable_steps(restart, options.images, first.nat)
        return RenderedStep(step, neb.neb_text(calc, path, options, done), tuple(issues), None)

    def _render_environ(self, step: Step) -> RenderedStep:
        """The SCF again with Environ's pw.x, and ``environ.in`` beside its input."""
        scf = self.calculation(str(step.parent))
        post = _post(step.options)
        issues = environ.environ_issues(scf, post)
        if has_errors(issues):
            return RenderedStep(step, None, tuple(issues), None)
        if step.options.get("vacuum"):
            issues = []  # said once, for the run in the solvent
        calc = self.calculation(step.name)
        issues += [i for i in calc.validate() if i.level == "error"]
        text = environ.environ_text(calc, post, bool(step.options.get("vacuum")))
        files = ((environ.ENVIRON_IN, text),)
        return RenderedStep(step, calc.to_text(force=True), tuple(issues), None, calc, files=files)

    def _render_pw(self, step: Step) -> RenderedStep:
        issues: list[Issue] = []
        if step.kind == "nscf" and step.options.get("optics") and step.parent is not None:
            found = optics.optics_issues(self.calculation(step.parent), _post(step.options))
            issues += found
            if has_errors(found):
                return RenderedStep(step, None, tuple(issues), None)
        if step.kind == "nscf" and step.options.get("fermi") and step.parent is not None:
            found = fermi.fermi_issues(self.calculation(step.parent), _post(step.options))
            issues += found
            if has_errors(found):
                return RenderedStep(step, None, tuple(issues), None)
        if step.options.get("gw") and step.parent is not None:  # the nscf run and the bands
            try:
                counted, _ = self._counted(step.parent)
            except gw.GwError as exc:
                issue = Issue("error", "gw.magnetization", str(exc), "system.nspin")
                return RenderedStep(step, None, (issue,), None)
            if step.kind == "nscf":
                found = gw.gw_issues(counted, _post(step.options))
                issues += found
                if has_errors(found):
                    return RenderedStep(step, None, tuple(issues), None)
        if step.kind == "nscf" and step.options.get("epw") and step.parent is not None:
            found = _coupling_issues(self.calculation(step.parent), step)
            issues += found
            if has_errors(found):
                return RenderedStep(step, None, tuple(issues), None)
        if step.kind == "nscf" and step.options.get("wannier") and step.parent is not None:
            _, found = wannier.wannier_setup(self.calculation(step.parent), _post(step.options))
            issues += found
            if has_errors(found):
                return RenderedStep(step, None, tuple(issues), None)
        if (
            step.kind == "bands"
            and step.parent is not None
            and not step.options.get("wannier_compare")
        ):
            issues += kpath_issues(self.calculation(step.parent).structure)
            if issues:
                return RenderedStep(step, None, tuple(issues), None)
        try:
            calc = self.calculation(step.name)
        except KPathError as exc:
            issue = Issue("error", "kpath.invalid", str(exc), "path")
            return RenderedStep(step, None, (issue,), None)
        except WorkflowError as exc:
            if step.kind == "bands" and step.options.get("wannier_compare"):
                issue = Issue("error", "wannier.invalid", str(exc), "wannier")
                return RenderedStep(step, None, (issue,), None)
            if step.kind != "variant":
                raise
            issue = Issue("error", "variant.invalid", str(exc), "variant")
            return RenderedStep(step, None, (issue,), None)
        issues += calc.validate()
        copy_from = step.parent if step.kind in STARTS_FROM_PARENT else None
        text = calc.to_text(force=True)
        return RenderedStep(step, text, tuple(issues), copy_from, calc, self._paths.get(step.name))

    def _render_epsilon(self, step: Step) -> RenderedStep:
        if step.parent is None:
            raise WorkflowError(f"Step {step.name!r} has no parent to read from.")
        nscf = self.calculation(step.parent)
        scf = self.calculation(self.workflow.step(step.parent).parent or step.parent)
        post = _post(step.options)
        issues = optics.optics_issues(scf, post)
        where = posixpath.normpath(
            posixpath.join("..", step.parent, str(nscf.get("control", "outdir", DEFAULT_OUTDIR)))
        )
        try:
            text = optics.epsilon_text(nscf, post, where, step.options.get("parameters"))
        except optics.OpticsError as exc:
            issues.append(Issue("error", "optics.managed", str(exc), "optics"))
            return RenderedStep(step, None, tuple(issues), None)
        return RenderedStep(step, text, tuple(issues), None)

    def _render_btp2(self, step: Step) -> RenderedStep:
        """``btp2 interpolate`` reads the nscf's XML in place; ``btp2 integrate`` gets the
        interpolation copied in. The 'input' only records the command."""
        scf_step = next(
            (a for a in self.workflow.ancestors(step.name) if a.kind in SELF_CONSISTENT), None
        )
        if scf_step is None:
            raise WorkflowError(f"Step {step.name!r} needs an SCF step above it.")
        issues = transport.transport_issues(self.calculation(scf_step.name), _post(step.options))
        copies = ((step.parent or "", transport.BT2),) if step.kind == "btp2t" else ()
        text = "# btp2 " + " ".join(step.arguments) + "\n"
        return RenderedStep(step, text, tuple(issues), None, copy_files=copies)

    def _counted(self, name: str) -> tuple[PwCalculation, bool]:
        """The SCF below a GW run with the magnetization that says how many bands each spin fills,
        and whether that is known. It is once the SCF ran; before, the starting moments tell."""
        from pwgui.core.run.local import xml_path_for

        scf = self.calculation(name)
        if not gw.is_polarized(scf) or gw.fixed_magnetization(scf) is not None:
            return scf, True
        if self.steps_dir is not None:
            xml = xml_path_for(scf, self.steps_dir / name)
            if xml.is_file():
                total = read_pw_xml(xml).total_magnetization
                if total is not None:
                    return gw.with_magnetization(scf, total), True
        return scf, False

    def _render_gw(self, step: Step) -> RenderedStep:
        """p2y, Yambo's setup and ypp take arguments only (their 'input' records the command); yambo
        reads ``yambo.in`` and, in place, the SAVE directory of the ``p2y`` step."""
        nscf = next((a for a in self.workflow.ancestors(step.name) if a.kind == "nscf"), None)
        if nscf is None or nscf.parent is None:
            raise WorkflowError(f"Step {step.name!r} needs an nscf step above it.")
        try:
            scf, known = self._counted(nscf.parent)
        except gw.GwError as exc:
            issue = Issue("error", "gw.magnetization", str(exc), "system.nspin")
            return RenderedStep(step, None, (issue,), None)
        post = _post(step.options)
        issues = gw.gw_issues(scf, post)
        if step.kind in ("bse", "excitons") and not has_errors(issues):
            issues += bse.bse_issues(scf, post)
        if has_errors(issues):
            return RenderedStep(step, None, tuple(issues), None)
        if step.kind == "bse":
            text = bse.bse_text(scf, post, f"../gw/{gw.JOB}")
            return RenderedStep(step, text, tuple(issues), None, provisional=not known)
        if step.kind != "gw":
            text = f"# {step.program} " + " ".join(step.arguments) + "\n"
        elif step.options.get("check"):
            bands, block = int(step.options["check_bands"]), float(step.options["check_block_ry"])
            text = gw.gw_text(scf, post, bands, block, edges_only=True)
        else:
            text = gw.gw_text(scf, post)
        return RenderedStep(step, text, (), None, provisional=not known)

    def _render_bader(self, step: Step) -> RenderedStep:
        """``bader <cube> [-ref <cube>]``: the cubes of the pp.x steps above are copied in. The
        'input' is only a record of the command (bader reads its files by name)."""
        scf_step = next(
            (a for a in self.workflow.ancestors(step.name) if a.kind in SELF_CONSISTENT), None
        )
        if scf_step is None:
            raise WorkflowError(f"Step {step.name!r} needs an SCF step above it.")
        scf = self.calculation(scf_step.name)
        issues = bader.bader_issues(scf, _post(step.options))
        copies = [(step.parent or "", str(step.options.get("cube", "")))]
        if step.options.get("reference_step"):
            copies.append((str(step.options["reference_step"]), str(step.options["reference"])))
        text = "# bader " + " ".join(step.arguments) + "\n"
        return RenderedStep(step, text, tuple(issues), None, copy_files=tuple(copies))

    def _render_tddfpt(self, step: Step) -> RenderedStep:
        """turbo_lanczos.x / turbo_eels.x / turbo_spectrum.x: they read the SCF's outdir."""
        scf_step = next(
            (a for a in self.workflow.ancestors(step.name) if a.kind in SELF_CONSISTENT), None
        )
        if scf_step is None:
            raise WorkflowError(f"Step {step.name!r} needs an SCF step above it.")
        scf = self.calculation(scf_step.name)
        mode = "eels" if step.kind == "eels" or step.options.get("mode") == "eels" else "molecule"
        post = _post(step.options)
        issues = tddfpt.tddfpt_issues(scf, post, mode)
        where = posixpath.normpath(
            posixpath.join("..", scf_step.name, str(scf.get("control", "outdir", DEFAULT_OUTDIR)))
        )
        extra = step.options.get("parameters")
        try:
            write = tddfpt.spectrum_text if step.kind == "tds" else tddfpt.lanczos_text
            text = write(scf, post, mode, where, extra)
        except tddfpt.TddfptError as exc:
            code = "eels.managed" if mode == "eels" else "tddfpt.managed"
            issues.append(Issue("error", code, str(exc), "tddfpt"))
            return RenderedStep(step, None, tuple(issues), None)
        return RenderedStep(step, text, tuple(issues), None)

    def _render_phonon(self, step: Step) -> RenderedStep:
        """ph.x reads the SCF's outdir; q2r.x and matdyn.x the directory of the step above."""
        scf_step = next(
            (a for a in self.workflow.ancestors(step.name) if a.kind in SELF_CONSISTENT), None
        )
        if scf_step is None:
            raise WorkflowError(f"Step {step.name!r} needs an SCF step above it.")
        scf = self.calculation(scf_step.name)
        post = _post(step.options)
        molecule = bool(step.options.get("vibrations"))
        if molecule:
            issues = vibrations.vibration_issues(scf, post)
            if any(s.kind == "ph" and s is not step for s in self.workflow.steps):
                message = "Phonons and vibrations exclude each other: a crystal or a molecule."
                issues.append(Issue("error", "vibrations.phonons", message, "vibrations"))
        else:
            issues = phonon.phonon_issues(scf, post)
        if has_errors(issues):
            return RenderedStep(step, None, tuple(issues), None)
        if step.kind != "ph":
            issues = []  # warnings are about ph.x: said once
        above = posixpath.join("..", str(step.parent))
        extra = step.options.get("parameters")
        path: KPath | None = None
        recovers: str | None = None
        try:
            if step.kind == "ph":
                outdir = str(scf.get("control", "outdir", DEFAULT_OUTDIR))
                where = posixpath.normpath(posixpath.join(above, outdir))
                if self.steps_dir is not None:
                    prefix = str(scf.get("control", "prefix", DEFAULT_PREFIX))
                    if phonon.can_recover(self.steps_dir / step.name / where, prefix):
                        recovers = where
                write = vibrations.ph_text if molecule else phonon.ph_text
                text = write(scf, post, where, extra, recover=recovers is not None)
            elif step.kind == "q2r":
                text = phonon.q2r_text(scf, post, above, extra)
            elif step.options.get("dos"):
                text = phonon.dos_text(scf, post, above, extra)
            else:
                path = kpath(scf.structure, post.path_density, post.path)
                text = phonon.dispersion_text(scf, post, above, path, extra)
        except KPathError as exc:
            issue = Issue("error", "kpath.invalid", str(exc), "path")
            return RenderedStep(step, None, (*issues, issue), None)
        except phonon.PhononError as exc:
            issue = Issue("error", "phonon.managed", str(exc), "phonon")
            return RenderedStep(step, None, (*issues, issue), None)
        return RenderedStep(step, text, tuple(issues), None, kpath=path, recovers=recovers)

    def _render_epw(self, step: Step) -> RenderedStep:
        """The coupling step reads ph.x's files and the full-mesh nscf's outdir, a carrier's run the
        coupling step's; both by links. What they need to know from those (the erfc fit, the band
        edge on the fine mesh) exists only once the steps have run."""
        scf_step = next(a for a in self.workflow.ancestors(step.name) if a.kind in SELF_CONSISTENT)
        scf = self.calculation(scf_step.name)
        post = _post(step.options)
        issues = _coupling_issues(scf, step)
        setup, _ = epw.epw_setup(scf, post)
        if setup is None or has_errors(issues):
            return RenderedStep(step, None, tuple(issues), None)
        prefix = str(scf.get("control", "prefix", DEFAULT_PREFIX))
        outdir = epw.outdir_of(scf)
        bands = posixpath.normpath(posixpath.join("..", "enscf", outdir))
        steps = self.steps_dir
        ran = steps is not None and (steps / str(step.parent)).is_dir()
        links: dict[str, Path] = {}
        unneeded = ""
        above = None if steps is None or not ran else steps / str(step.parent)
        try:
            if step.kind == "a2f":
                text = supercond.a2f_text(scf, post, setup, "./out")
                if above is not None and steps is not None:
                    links = epw.mobility_links(above, steps / "enscf" / outdir, prefix, "out")
            elif step.kind == "eliashberg":
                text, links, unneeded = self._eliashberg(step, scf, post, setup, above, prefix)
            elif step.kind == "epw":
                fit = None
                if setup.fit:
                    fit, issue = self._scdm_fit(coupling=True)
                    if issue is not None:
                        return RenderedStep(step, None, (issue,), None)
                    ran = ran and fit is not None
                text = epw.coupling_text(scf, post, setup, bands, fit)
                if ran and steps is not None:
                    links = epw.coupling_links(
                        steps / str(step.parent), steps / scf_step.name / outdir, prefix
                    )
            else:
                carrier: epw.Carrier = step.options["carrier"]
                edge = 0.0
                if above is not None and steps is not None:
                    h = epw.read_hamiltonian(above / f"{prefix}_hr.dat")
                    mesh = epw.fine_mesh(scf.structure, post)
                    edge = epw.band_edges(h, mesh, occupied_bands(scf)).of(carrier)
                    links = epw.mobility_links(above, steps / "enscf" / outdir, prefix, "out")
                text = epw.mobility_text(scf, post, setup, carrier, edge, "./out")
        except epw.EpwError as exc:
            issue = Issue("error", "mobility.files", str(exc), "mobility")
            return RenderedStep(step, None, (issue,), None)
        relative = () if steps is None else tuple(
            (path.relative_to(steps).as_posix(), name) for name, path in links.items()
        )  # fmt: skip
        return RenderedStep(
            step, text, (), None, provisional=not ran, links=relative, unneeded=unneeded
        )

    def _eliashberg(
        self,
        step: Step,
        scf: PwCalculation,
        post: PostOptions,
        setup: wannier.WannierSetup,
        above: Path | None,
        prefix: str,
    ) -> tuple[str, dict[str, Path], str]:
        """The input of a run that solves the Eliashberg equations, its links, and why it is not
        needed. Its temperatures follow from the Eliashberg function: before that is known they
        are placeholders."""
        gap = step.options.get("solve") == "gap"
        write = supercond.gap_text if gap else supercond.tc_text
        if above is None:
            return write(scf, post, setup, (1.0,), 100.0, "./out", prefix), {}, ""
        spectrum = supercond.read_a2f(above / f"{prefix}.a2f")
        unneeded = supercond.nothing_to_solve(spectrum, post.supercond_muc)
        top = float(spectrum.energies_mev[-1])
        if unneeded:
            return write(scf, post, setup, (1.0,), top, "./out", prefix), {}, unneeded
        temperatures = supercond.tc_temperatures(spectrum, post.supercond_muc)
        if gap:
            tc = supercond.tc_estimates(spectrum, post.supercond_muc).allen_dynes
            with contextlib.suppress(supercond.SupercondError):  # not run yet: the estimate
                tc = supercond.read_eigenvalues(above.parent / "tc" / "epw.out").tc or tc
            temperatures = supercond.gap_temperatures(post, tc, top)
        anisotropic = gap and post.supercond_gap == "anisotropic"
        links = supercond.solver_links(above, "out", prefix, "out", anisotropic)
        return write(scf, post, setup, temperatures, top, "./out", prefix), links, ""

    def _wannier_nscf(self, step: Step) -> Step:
        """The nscf step a Wannier90 step belongs to (its closest such ancestor)."""
        for ancestor in self.workflow.ancestors(step.name):
            if ancestor.kind == "nscf" and ancestor.options.get("wannier"):
                return ancestor
        raise WorkflowError(f"Step {step.name!r} needs a Wannier90 nscf step above it.")

    def _scf_fermi(self, step: Step) -> float | None:
        for ancestor in self.workflow.ancestors(step.name):
            if ancestor.kind in SELF_CONSISTENT and ancestor.name in self.fermi:
                return self.fermi[ancestor.name]
        return None

    def _scdm_fit(self, coupling: bool = False) -> tuple[wannier.ScdmFit | None, Issue | None]:
        """The projectability fit of the ``wproj`` step's output (``coupling``: of ``eproj``, for
        EPW): None while it has not run."""
        proj = next(
            (
                s
                for s in self.workflow.steps
                if s.kind == "projwfc"
                and s.options.get("wannier")
                and bool(s.options.get("epw")) == coupling
            ),
            None,
        )
        if proj is None or self.steps_dir is None:
            return None, None
        out = self.steps_dir / proj.name / proj.output_name
        if not out.is_file():
            return None, None
        try:
            return wannier.fit_scdm(*wannier.read_projectability(out)), None
        except wannier.WannierError as exc:
            return None, Issue("error", "wannier.fit", str(exc), "wannier")

    def _render_wannier(self, step: Step) -> RenderedStep:
        """``wannier90.x -pp``/``wannier90.x`` (the ``.win`` file) or pw2wannier90.x."""
        nscf_step = self._wannier_nscf(step)
        assert nscf_step.parent is not None
        post = _post(nscf_step.options)
        scf = self.calculation(nscf_step.parent)
        setup, issues = wannier.wannier_setup(scf, post)
        if setup is None:
            return RenderedStep(step, None, tuple(issues), None)
        nscf = self.calculation(nscf_step.name)
        fermi = self._scf_fermi(step)
        waiting = setup.mode == "erfc" and fermi is None
        if setup.fit:
            fit, fit_issue = self._scdm_fit()
            if fit_issue is not None:
                return RenderedStep(step, None, (*issues, fit_issue), None)
            waiting = fit is None
            if fit is not None:  # absolute energies: no Fermi energy to add
                setup = dataclasses.replace(
                    setup, mu_offset_ev=fit.mu_ev, sigma_ev=fit.sigma_ev, froz_ev=fit.froz_ev
                )
                fermi = 0.0
        if step.kind == "pw2wan":
            where = posixpath.normpath(
                posixpath.join(
                    "..", nscf_step.name, str(nscf.get("control", "outdir", DEFAULT_OUTDIR))
                )
            )
            inp = NamelistInput(
                "pw2wannier90",
                {"inputpp": wannier.pw2wannier_parameters(setup, fermi)},
                parent=nscf,
                qe_version=nscf.qe_version,
                outdir_override=where,
            )
            issues += inp.validate()
            text = inp.to_text(force=True)
            copies: tuple[tuple[str, str], ...] = ((step.parent or "", f"{WANNIER_SEEDNAME}.nnkp"),)
        else:
            path = None
            if not kpath_issues(nscf.structure):
                path = kpath(nscf.structure, post.path_density, post.path)
            text = wannier.win_text(setup, nscf, path, fermi)
            copies = (
                ()
                if step.kind == "w90pp"
                else tuple(
                    (step.parent or "", f"{WANNIER_SEEDNAME}.{ext}")
                    for ext in ("mmn", "amn", "eig")
                )
            )
        return RenderedStep(step, text, tuple(issues), None, provisional=waiting, copy_files=copies)

    def _render_post(self, step: Step) -> RenderedStep:
        if step.parent is None:
            raise WorkflowError(f"Step {step.name!r} has no parent to read from.")
        parent = self.calculation(step.parent)
        outdir = str(parent.get("control", "outdir", DEFAULT_OUTDIR))
        where = posixpath.normpath(posixpath.join("..", step.parent, outdir))
        params: dict[str, dict[str, Any]] = {}
        system = parent.params().get("system", {})
        if step.kind in ("dos", "projwfc") and system.get("occupations") == "smearing":
            # the parent's broadening (Ry); with tetrahedra the programs integrate as pw.x did
            params[step.kind] = {"degauss": system.get("degauss", 0.01)}
        broadening = step.options.get("dos_broadening_ev")
        if step.kind in ("dos", "projwfc") and broadening is not None:
            params[step.kind] = {"degauss": float(broadening) / RY_EV}  # Ry, as the .def says
        step_ev = step.options.get("dos_step_ev")
        if step.kind in ("dos", "projwfc") and step_ev is not None:
            params.setdefault(step.kind, {})["DeltaE"] = float(step_ev)  # eV
        if step.kind == "pp":
            params["inputpp"] = {"plot_num": step.options.get("plot_num")}
        if step.kind == "hp":
            params.update(
                hp_parameters(
                    parent.structure,
                    float(step.options.get("q_spacing", DEFAULT_Q_SPACING)),
                    float(step.options.get("conv_thr_chi", DEFAULT_CONV_THR_CHI)),
                )
            )
        for namelist, values in (step.options.get("parameters") or {}).items():
            params.setdefault(namelist, {}).update(values)
        inp = NamelistInput(
            step.kind,  # type: ignore[arg-type]
            params,
            parent=parent,
            qe_version=parent.qe_version,
            outdir_override=where,
        )
        issues = list(inp.validate())
        if step.options.get("work_function"):
            axis = step.options.get("axis")
            issues += work_function_issues(parent.structure, axis, parent.params())
        return RenderedStep(step, inp.to_text(force=True), tuple(issues), None)


def render_step(
    workflow: Workflow,
    name: str,
    structures: Mapping[str, Structure] | None = None,
    fermi: Mapping[str, float] | None = None,
    steps_dir: Path | None = None,
) -> RenderedStep:
    """The input of step ``name``, given the final structures of finished steps and the Fermi
    energies (eV) of finished SCF steps (by name), and the directory of the steps' files."""
    return _Renderer(workflow, structures or {}, fermi, steps_dir).render(name)


def render_all(
    workflow: Workflow, structures: Mapping[str, Structure] | None = None
) -> dict[str, RenderedStep]:
    """Every step's input (in run order) with the structures known now."""
    renderer = _Renderer(workflow, structures or {})
    return {s.name: renderer.render(s.name) for s in workflow.steps}


def workflow_issues(workflow: Workflow) -> list[tuple[str, Issue]]:
    """(step name, issue) for every step, as planned before running."""
    return [(name, i) for name, r in render_all(workflow).items() for i in r.issues]


__all__ = [
    "KPATH_FILE",
    "RenderedStep",
    "moves_atoms",
    "render_all",
    "render_step",
    "scf_after",
    "workflow_issues",
]
