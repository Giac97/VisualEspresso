# SPDX-License-Identifier: GPL-3.0-or-later
"""Phases and the model of a phase diagram (M5 WP6a): what the user picks, and what it resolves to.

A :class:`PhaseDiagramSpec` is versioned JSON (the project keeps it); it names finished project
calculations by id. :func:`build_system` reads their energies, compositions and settings from
the project into a :class:`System`, which the pure functions of ``diagram`` and ``compat`` use.
Energies are never stored: they are recomputed from the runs on load.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pwgui.core.workflow.model import PROGRAMS
from pwgui.errors import PwguiError

if TYPE_CHECKING:
    from pwgui.core.project.store import Project
    from pwgui.core.qe.phonon import PhononDos

SPEC_FORMAT = 2  # 2: vibrations (M6 WP4); format 1 still loads
ReservoirKind = Literal["gas", "solid", "free"]
#: a norm: "area" (eV/Å², per area × surfaces), "cell" (per cell) or "N:<element>" (per atom)
Norm = str


class ThermoError(PwguiError):
    """A phase diagram that cannot be set up (a missing run, a bad spec)."""

    def __init__(self, message: str, code: str = "thermo.error") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PhaseSpec:
    id: str  # the calculation's id
    label: str = ""
    surfaces: int = 0  # 2 for a symmetric slab, 1 for one side (dipole correction); 0 = not a slab
    correction_ev: float = 0.0  # added to the cell's energy (e.g. a zero-point energy)


@dataclass(frozen=True)
class ReservoirSpec:
    species: str  # the element exchanged
    kind: ReservoirKind
    reference: str | None = None  # calculation id: the molecule (gas) or element bulk (solid, free)
    gas: str | None = None  # name in the gas table (kind "gas")
    shift_ev: float = 0.0  # correction of the reference energy per molecule/atom (decision E5)
    fixed: float | None = None  # log10(p/bar) for a gas, Δμ (eV) for free, when not on an axis


@dataclass(frozen=True)
class AxisSpec:
    variable: str  # "T", "p.<species>" (log10 of the pressure in bar) or "dmu.<species>" (eV)
    start: float
    stop: float
    points: int = 50


@dataclass(frozen=True)
class PhaseDiagramSpec:
    name: str
    phases: tuple[PhaseSpec, ...]
    reservoirs: tuple[ReservoirSpec, ...]
    axes: tuple[AxisSpec, ...]
    temperature: float = 300.0  # K, when T is not an axis
    norm: Norm = "area"
    limits: tuple[str, ...] = ()  # bulk calculations whose formation bounds the valid window
    #: add the harmonic F_vib(T) of every solid whose workflow has phonons
    vibrations: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": SPEC_FORMAT,
            "name": self.name,
            "phases": [dict(vars(p)) for p in self.phases],
            "reservoirs": [dict(vars(r)) for r in self.reservoirs],
            "axes": [dict(vars(a)) for a in self.axes],
            "temperature": self.temperature,
            "norm": self.norm,
            "limits": list(self.limits),
            "vibrations": self.vibrations,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PhaseDiagramSpec:
        if data.get("format") not in (1, SPEC_FORMAT):
            raise ThermoError(
                f"Unsupported phase diagram (format {data.get('format')!r}); it was written by "
                "another PWGui version."
            )
        return cls(
            name=str(data["name"]),
            phases=tuple(PhaseSpec(**p) for p in data["phases"]),
            reservoirs=tuple(ReservoirSpec(**r) for r in data["reservoirs"]),
            axes=tuple(AxisSpec(**a) for a in data["axes"]),
            temperature=float(data.get("temperature", 300.0)),
            norm=str(data.get("norm", "area")),
            limits=tuple(data.get("limits", ())),
            vibrations=bool(data.get("vibrations", False)),
        )


@dataclass(frozen=True)
class Phase:
    """A finished calculation as a phase: its energy, composition and what compat compares."""

    id: str
    label: str
    energy_ev: float
    composition: Mapping[str, int]
    area_ang2: float
    surfaces: int = 0
    correction_ev: float = 0.0
    status: str = "finished"
    converged: bool = True
    settings: Mapping[str, Any] = field(default_factory=dict)
    kpoints: Mapping[str, Any] = field(default_factory=dict)
    lateral: tuple[float, float, float] = (0.0, 0.0, 0.0)  # |a|, |b|, a·b (Å, Å, Å²)
    slab_symmetric: bool | None = None  # z profile mirrors about its centre (None: not a slab)
    dipole_correction: bool = False
    #: the cell's phonon DOS when the diagram uses vibrations and the run's workflow has one
    phonons: PhononDos | None = None
    #: a gas reference's molecular zero-point energy (its table starts from the molecule at 0 K)
    zero_point_ev: float | None = None

    def free_energy(self, temperature: ArrayLike) -> NDArray[np.float64]:
        """G(T) of the cell: E_DFT, the user's constant and, with phonons, the harmonic F_vib
        (its zero-point energy included). pV is neglected, as usual for solids."""
        t = np.asarray(temperature, float)
        total = np.full(t.shape, self.energy_ev + self.correction_ev)
        if self.phonons is not None:
            from pwgui.core.qe.phonon import thermodynamics

            unique, where = np.unique(t, return_inverse=True)
            f_vib = thermodynamics(self.phonons, unique).free_energy
            total = total + f_vib[where].reshape(t.shape)
        return np.asarray(total, float)

    def norm(self, kind: Norm) -> float:
        if kind == "area":
            return self.area_ang2 * max(self.surfaces, 1)
        if kind == "cell":
            return 1.0
        if kind.startswith("N:"):
            n = self.composition.get(kind[2:], 0)
            if n == 0:
                raise ThermoError(
                    f"{self.label} has no {kind[2:]} atoms to normalise by.", "thermo.bad_norm"
                )
            return float(n)
        raise ThermoError(f"Unknown normalisation {kind!r}.", "thermo.bad_norm")


@dataclass(frozen=True)
class System:
    """A spec with its runs read in: what ``evaluate`` and ``check`` work on."""

    spec: PhaseDiagramSpec
    phases: tuple[Phase, ...]
    references: Mapping[str, Phase]  # reservoir species -> its reference run
    limits: tuple[Phase, ...] = ()
    missing: tuple[tuple[str, str], ...] = ()  # (calculation id, why) for runs that cannot be read


def _lateral(cell: np.ndarray) -> tuple[float, float, float]:
    a, b = cell[0], cell[1]
    return (float(np.linalg.norm(a)), float(np.linalg.norm(b)), float(np.dot(a, b)))


def slab_is_symmetric(positions: np.ndarray, numbers: np.ndarray, cell: np.ndarray) -> bool:
    """Whether the (Z, height) profile along the surface normal mirrors about its centre.
    Necessary for two equal surfaces (a mirror or inversion maps one onto the other)."""
    normal = np.cross(cell[0], cell[1])
    normal = normal / np.linalg.norm(normal)
    z: NDArray[np.float64] = np.asarray(positions @ normal, dtype=np.float64)
    centre = (float(np.max(z)) + float(np.min(z))) / 2
    h = z - centre
    for zi, hi in zip(numbers, h, strict=True):
        partners = (numbers == zi) & (np.abs(h + hi) < 0.1)
        if not partners.any():
            return False
    return True


@dataclass(frozen=True)
class Candidate:
    """A finished calculation that can be a phase or a reference."""

    id: str
    label: str
    formula: str
    energy_ev: float
    composition: Mapping[str, int]


def _hubbard_by_element(
    data: Mapping[str, Any] | None, pseudos: Mapping[str, Mapping[str, Any]]
) -> dict[str, str]:
    """Element → its Hubbard corrections as text ("3d 4 eV (ortho-atomic)"), without the kind
    labels: ``Fe1``/``Fe2`` in one run and ``Fe`` in another are the same method."""
    found: dict[str, set[str]] = {}
    for kind, manifold, u in (data or {}).get("u", ()):
        if float(u):
            text = f"{manifold} {float(u):g} eV ({(data or {}).get('projector')})"
            found.setdefault(str(pseudos[kind]["element"]), set()).add(text)
    return {element: ", ".join(sorted(texts)) for element, texts in sorted(found.items())}


def method_settings(data: Mapping[str, Any], results: Mapping[str, Any]) -> dict[str, Any]:
    """What decides whether total energies can be compared, from a stored input and its results.
    Pseudopotentials (md5) and Hubbard U are by element."""
    parameters = data.get("parameters") or {}
    groups = {k.lower(): {n.lower(): v for n, v in d.items()} for k, d in parameters.items()}
    system = groups.get("system", {})
    pseudos = data.get("pseudos") or {}
    return {
        "functional": results.get("functional") or system.get("input_dft"),
        "pseudos": {ref["element"]: ref["md5"] for ref in pseudos.values()},
        "ecutwfc": system.get("ecutwfc"),
        "ecutrho": system.get("ecutrho"),
        "nspin": system.get("nspin", 1),
        "vdw_corr": system.get("vdw_corr"),
        "hubbard": _hubbard_by_element(data.get("hubbard"), pseudos),
    }


def _composition(project: Project, rec: Any) -> dict[str, int]:
    results = rec.results or {}
    structure = project.get_structure(results.get("final_structure_id") or rec.structure_id)
    if structure.nat != int(results.get("nat", structure.nat)):
        structure = project.get_structure(rec.structure_id)
    composition: dict[str, int] = {}
    for sym in structure.symbols:
        composition[sym] = composition.get(sym, 0) + 1
    return composition


def candidates(project: Project) -> list[Candidate]:
    """The project's finished calculations with an energy (workflow steps included)."""
    out = []
    for rec in project.list_calculations():
        if rec.status != "finished" or rec.energy_ev is None:
            continue
        if rec.program == PROGRAMS["environ"]:  # an energy in a solvent, or with its corrections
            continue
        comp = _composition(project, rec)
        formula = "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(comp.items()))
        out.append(Candidate(rec.id, rec.label or rec.id[:8], formula, rec.energy_ev, comp))
    return out


def phonon_dos(project: Project, rec: Any) -> PhononDos | None:
    """The phonon DOS of the calculation ``rec``: its workflow computed phonons on the structure
    ``rec`` ended with. None without phonons; ThermoError when they have no free energy."""
    from pwgui.core.qe.phonon import PhononError, thermodynamics
    from pwgui.core.workflow.phonon_data import load_phonons, phonon_parents
    from pwgui.errors import WorkflowError

    if rec.workflow_id is None:
        return None
    workdir = project.get_workflow(rec.workflow_id).workdir
    try:
        if rec.step not in phonon_parents(workdir):
            return None
        dos = load_phonons(workdir).dos
    except WorkflowError:
        return None
    if dos is not None:
        try:
            thermodynamics(dos, [0.0])
        except PhononError as exc:
            raise ThermoError(f"{rec.label}: {exc}", "thermo.unstable") from None
    return dos


def molecule_zero_point(project: Project, rec: Any) -> float | None:
    """½ Σ ħω of the molecule ``rec`` ended with, from its workflow's vibrations step; None
    without one. ThermoError when the molecule is not at a minimum."""
    from pwgui.core.workflow.phonon_data import phonon_parents
    from pwgui.core.workflow.vibration_data import load_vibrations
    from pwgui.errors import WorkflowError

    if rec.workflow_id is None:
        return None
    workdir = project.get_workflow(rec.workflow_id).workdir
    try:
        if rec.step not in phonon_parents(workdir):
            return None
        modes = load_vibrations(workdir).modes
    except WorkflowError:
        return None
    if modes is not None and modes.imaginary:
        raise ThermoError(f"{rec.label}: the molecule has imaginary modes.", "thermo.unstable")
    return None if modes is None else modes.zero_point_ev


def load_phase(
    project: Project, spec: PhaseSpec, vibrations: bool = False, gas: bool = False
) -> Phase:
    """Read a finished calculation as a phase. ``vibrations`` adds its phonons, or for a ``gas``
    reference the molecule's zero-point energy, if its workflow computed them.
    Raises :class:`ThermoError` if it is gone, unfinished, has no energy or is unstable."""
    from pwgui.core.project.db import ProjectError

    try:
        rec = project.get_calculation(spec.id)
    except ProjectError:
        raise ThermoError(
            f"The calculation {spec.id[:8]} is not in the project any more (deleted?).",
            "thermo.run_missing",
        ) from None
    label = spec.label or rec.label or spec.id[:8]
    results = rec.results or {}
    energy = rec.energy_ev
    if energy is None:
        raise ThermoError(
            f"{label} has no energy (status {rec.status}). Run it first.", "thermo.unconverged"
        )
    composition = _composition(project, rec)
    structure = project.get_structure(results.get("final_structure_id") or rec.structure_id)
    if structure.nat != int(results.get("nat", structure.nat)):
        structure = project.get_structure(rec.structure_id)
    data = project.calculation_input(spec.id)
    if "parameters" not in data:
        raise ThermoError(
            f"{label}: its settings were not recorded (a step of a workflow of an older PWGui, or "
            "one without settings of its own). Choose the workflow's first calculation.",
            "thermo.settings",
        )
    params: dict[str, dict[str, Any]] = {
        k.lower(): {n.lower(): v for n, v in d.items()} for k, d in data["parameters"].items()
    }
    control = params.get("control", {})
    settings = method_settings(data, results)
    slab = spec.surfaces > 0
    return Phase(
        id=spec.id,
        label=label,
        energy_ev=energy,
        composition=composition,
        area_ang2=float(np.linalg.norm(np.cross(structure.cell[0], structure.cell[1]))),
        surfaces=spec.surfaces,
        correction_ev=spec.correction_ev,
        status=rec.status,
        converged=bool(results.get("converged", True)) and rec.status == "finished",
        settings=settings,
        kpoints=data.get("kpoints") or {},
        lateral=_lateral(structure.cell),
        slab_symmetric=slab_is_symmetric(structure.positions, structure.numbers, structure.cell)
        if slab
        else None,
        dipole_correction=bool(control.get("tefield") and control.get("dipfield")),
        phonons=phonon_dos(project, rec) if vibrations and not gas else None,
        zero_point_ev=molecule_zero_point(project, rec) if vibrations and gas else None,
    )


def build_system(project: Project, spec: PhaseDiagramSpec) -> System:
    """Resolve every run of ``spec``; runs that cannot be read are listed in ``missing``."""
    missing: list[tuple[str, str]] = []

    def load(ps: PhaseSpec, vibrations: bool = spec.vibrations, gas: bool = False) -> Phase | None:
        try:
            return load_phase(project, ps, vibrations, gas)
        except ThermoError as exc:
            missing.append((ps.id, str(exc)))
            return None

    phases = [p for ps in spec.phases if (p := load(ps)) is not None]
    refs: dict[str, Phase] = {}
    for r in spec.reservoirs:
        # a free reservoir counts from the static energy
        wanted = spec.vibrations and r.kind != "free"
        if r.reference and (p := load(PhaseSpec(r.reference), wanted, r.kind == "gas")) is not None:
            refs[r.species] = p
    limits = [p for lid in spec.limits if (p := load(PhaseSpec(lid))) is not None]
    return System(spec, tuple(phases), refs, tuple(limits), tuple(missing))
