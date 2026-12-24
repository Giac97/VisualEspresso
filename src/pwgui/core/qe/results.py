# SPDX-License-Identifier: GPL-3.0-or-later
"""Results of a pw.x run from ``data-file-schema.xml``.

The XML is in **Hartree atomic units** (Ha, bohr, Ha/bohr, Ha/bohr³), unlike ``pw.out`` (Ry). Values
are converted to PWGui's units (eV, Å, eV/Å, GPa) with QE's own constants. The stress follows
ASE's sign convention (tensile positive, the negative of QE's); ``pressure_gpa`` is QE's P.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.pw_out import IonicStep, read_pw_out
from pwgui.core.structure.model import Structure
from pwgui.errors import PwguiError
from pwgui.units import BOHR_ANG, HA_BOHR3_TO_GPA, HA_BOHR_TO_EV_ANG, HA_EV


class ResultsError(PwguiError):
    """A pw.x XML file is missing, unreadable or incomplete."""


@dataclass(frozen=True, eq=False)
class PwResults:
    """Results of a pw.x run, read from ``data-file-schema.xml``.

    Units: eV, Å, eV/Å and GPa. Stress uses ASE's sign convention (tensile positive);
    :attr:`pressure_gpa` is QE's pressure."""

    qe_version: str | None
    exit_status: int | None
    converged: bool
    n_scf_steps: int | None
    energy_ev: float  # total energy (etot)
    fermi_ev: float | None
    homo_ev: float | None
    lumo_ev: float | None
    forces_ev_ang: NDArray[np.float64] | None  # nat × 3
    stress_gpa: NDArray[np.float64] | None  # 3 × 3, ASE sign convention
    nsym: int | None
    functional: str | None
    total_magnetization: float | None  # μB/cell (collinear spin-polarized runs)
    absolute_magnetization: float | None  # μB/cell
    site_magnetizations: tuple[float, ...] | None  # μB, per atom (integrated on spheres)
    wall_time_s: float | None
    structure: Structure  # final structure (kinds from the XML species names)
    steps: tuple[IonicStep, ...] = ()  # every converged SCF, from pw.out (if it was given)

    @property
    def pressure_gpa(self) -> float | None:
        """QE's pressure P = trace(σ_QE)/3 (positive under compression)."""
        if self.stress_gpa is None:
            return None
        return float(-np.trace(self.stress_gpa) / 3.0)

    @property
    def max_force_ev_ang(self) -> float | None:
        if self.forces_ev_ang is None:
            return None
        norms = np.linalg.norm(self.forces_ev_ang, axis=1)
        return float(np.max(norms))

    @property
    def gap_ev(self) -> float | None:
        if self.homo_ev is None or self.lumo_ev is None:
            return None
        return max(0.0, self.lumo_ev - self.homo_ev)

    def to_dict(self) -> dict[str, Any]:
        """JSON form of the results (what a project stores; read by :func:`results_table`)."""
        return {
            "qe_version": self.qe_version,
            "converged": self.converged,
            "n_scf_steps": self.n_scf_steps,
            "energy_ev": self.energy_ev,
            "nat": self.structure.nat,
            "kinds": list(self.structure.kinds),
            "fermi_ev": self.fermi_ev,
            "homo_ev": self.homo_ev,
            "lumo_ev": self.lumo_ev,
            "gap_ev": self.gap_ev,
            "pressure_gpa": self.pressure_gpa,
            "max_force_ev_ang": self.max_force_ev_ang,
            "forces_ev_ang": None if self.forces_ev_ang is None else self.forces_ev_ang.tolist(),
            "stress_gpa": None if self.stress_gpa is None else self.stress_gpa.tolist(),
            "nsym": self.nsym,
            "functional": self.functional,
            "total_magnetization": self.total_magnetization,
            "absolute_magnetization": self.absolute_magnetization,
            "site_magnetizations": None
            if self.site_magnetizations is None
            else list(self.site_magnetizations),
            "wall_time_s": self.wall_time_s,
            "steps": [
                {
                    "energy_ev": s.energy_ev,
                    "max_force_ev_ang": s.max_force_ev_ang,
                    "pressure_gpa": s.pressure_gpa,
                    "scf_iterations": s.scf_iterations,
                    **({} if s.time_ps is None else {"time_ps": s.time_ps}),
                    **({} if s.temperature_k is None else {"temperature_k": s.temperature_k}),
                }
                for s in self.steps
            ],
        }

    def to_table(self) -> list[ResultRow]:
        """The summary table (see :func:`results_table`)."""
        return results_table(self.to_dict())

    def summary_lines(self) -> list[str]:
        """Human-readable summary (CLI and GUI log)."""
        lines = [f"Total energy   {self.energy_ev:.8f} eV ({self.energy_ev / HA_EV * 2:.8f} Ry)"]
        if not self.converged:
            lines.append("SCF NOT converged: the values below are not reliable.")
        if len(self.steps) > 1:
            lines.append(f"Ionic steps    {len(self.steps)} SCF cycles")
        if self.fermi_ev is not None and self.homo_ev is None:
            lines.append(f"Fermi energy   {self.fermi_ev:.4f} eV")
        if self.homo_ev is not None:
            text = f"HOMO           {self.homo_ev:.4f} eV"
            if self.gap_ev is not None:
                text += f", LUMO {self.lumo_ev:.4f} eV, gap {self.gap_ev:.4f} eV"
            lines.append(text)
        if self.total_magnetization is not None:
            lines.append(
                f"Magnetization  total {self.total_magnetization:.4f} μB, "
                f"absolute {self.absolute_magnetization or 0.0:.4f} μB per cell"
            )
        if self.max_force_ev_ang is not None:
            lines.append(f"Max force      {self.max_force_ev_ang:.6f} eV/Å")
        if self.pressure_gpa is not None:
            lines.append(f"Pressure       {self.pressure_gpa:.4f} GPa")
        if self.nsym is not None:
            lines.append(f"Symmetry ops   {self.nsym}")
        return lines


def _floats(text: str | None) -> list[float]:
    return [float(x) for x in (text or "").split()]


def _float(node: ET.Element, path: str) -> float | None:
    child = node.find(path)
    return float(child.text) if child is not None and child.text else None


def _int(node: ET.Element, path: str) -> int | None:
    child = node.find(path)
    return int(child.text) if child is not None and child.text else None


def _matrix(node: ET.Element | None, rows: int) -> NDArray[np.float64] | None:
    if node is None:
        return None
    values = np.array(_floats(node.text), dtype=float)
    if values.size != rows * 3:
        raise ResultsError(f"<{node.tag}> has {values.size} values, expected {rows * 3}.")
    return values.reshape(rows, 3)


def read_pw_xml(
    path: str | Path, pbc: Sequence[bool] | None = None, pw_out: str | Path | None = None
) -> PwResults:
    """Read pw.x's ``data-file-schema.xml``. ``pbc`` defaults to fully periodic.

    With ``pw_out`` (the run's pw.out), :attr:`PwResults.steps` lists every converged SCF of a
    relaxation; the final values still come from the XML."""
    path = Path(path)
    try:
        root = ET.parse(path).getroot()
    except FileNotFoundError:
        raise ResultsError(f"{path}: no pw.x XML file (did the run finish?).") from None
    except (ET.ParseError, OSError) as exc:
        raise ResultsError(f"{path}: cannot read the pw.x XML ({exc}).") from None
    output = root.find("output")
    if output is None:
        raise ResultsError(f"{path}: no <output> section; pw.x stopped before writing results.")

    creator = root.find("general_info/creator")
    etot = _float(output, "total_energy/etot")
    if etot is None:
        raise ResultsError(f"{path}: no total energy in <output>.")

    structure = _structure(output, path, pbc)
    nat = structure.nat
    forces = _matrix(output.find("forces"), nat)
    stress = _matrix(output.find("stress"), 3)
    steps = read_pw_out(pw_out).steps if pw_out is not None else ()
    if (root.findtext("input/control_variables/calculation") or "").strip() == "vc-md":
        stress = _vcmd_stress(stress, steps)

    mag = output.find("magnetization")
    lsda = mag is not None and (mag.findtext("lsda") or "").strip() == "true"
    sites = None
    if mag is not None:
        values = [float(s.text) for s in mag.iter("SiteMagnetization") if s.text and s.text.strip()]
        sites = tuple(values) if values else None

    band = output.find("band_structure")
    fermi = homo = lumo = None
    if band is not None:
        fermi = _float(band, "fermi_energy")
        homo = _float(band, "highestOccupiedLevel")
        lumo = _float(band, "lowestUnoccupiedLevel")
    total_wall = root.find("timing_info/total/wall")

    return PwResults(
        qe_version=creator.get("VERSION") if creator is not None else None,
        exit_status=_int(root, "exit_status"),
        converged=(output.findtext("convergence_info/scf_conv/convergence_achieved") or "")
        .strip()
        .lower()
        == "true",
        n_scf_steps=_int(output, "convergence_info/scf_conv/n_scf_steps"),
        energy_ev=etot * HA_EV,
        fermi_ev=None if fermi is None else fermi * HA_EV,
        homo_ev=None if homo is None else homo * HA_EV,
        lumo_ev=None if lumo is None else lumo * HA_EV,
        forces_ev_ang=None if forces is None else forces * HA_BOHR_TO_EV_ANG,
        stress_gpa=None if stress is None else -stress * HA_BOHR3_TO_GPA,
        nsym=_int(output, "symmetries/nsym"),
        functional=(output.findtext("dft/functional") or "").strip() or None,
        total_magnetization=_float(mag, "total") if lsda and mag is not None else None,
        absolute_magnetization=_float(mag, "absolute") if lsda and mag is not None else None,
        site_magnetizations=sites,
        wall_time_s=float(total_wall.text) if total_wall is not None and total_wall.text else None,
        structure=structure,
        steps=steps,
    )


def _vcmd_stress(
    stress: NDArray[np.float64] | None, steps: Sequence[IonicStep]
) -> NDArray[np.float64] | None:
    """The stress of a vc-md run (Ha/bohr³). pw.x's vcsmd multiplies it by the cell's volume
    before the XML is written, so it is scaled to the pressure in pw.out; None without that."""
    printed = steps[-1].pressure_gpa if steps else None
    if stress is None or printed is None:
        return None
    wrong = float(np.trace(stress)) / 3 * HA_BOHR3_TO_GPA
    return stress * (printed / wrong) if abs(wrong) > 1e-6 else None


def _structure(output: ET.Element, path: Path, pbc: Sequence[bool] | None) -> Structure:
    node = output.find("atomic_structure")
    if node is None:
        raise ResultsError(f"{path}: no final <atomic_structure>.")
    kinds: list[str] = []
    positions: list[list[float]] = []
    for atom in node.iter("atom"):
        kinds.append(atom.get("name", "X"))
        positions.append(_floats(atom.text))
    cell = [_floats(node.findtext(f"cell/a{i}")) for i in (1, 2, 3)]
    from pwgui.core.structure.model import element_of_kind

    symbols = []
    for kind in kinds:
        element = element_of_kind(kind)
        if element is None:
            raise ResultsError(f"{path}: cannot tell the element of species {kind!r}.")
        symbols.append(element)
    from ase import Atoms

    atoms = Atoms(
        symbols,
        positions=np.array(positions) * BOHR_ANG,
        cell=np.array(cell) * BOHR_ANG,
        pbc=list(pbc) if pbc is not None else True,
    )
    atoms.new_array("kinds", np.array(kinds, dtype=object))
    return Structure.from_ase(atoms, label="", provenance={"op": "pw.x result"})


class ResultRow(NamedTuple):
    """One line of a results table: the value as a number (or text) and as display text."""

    label: str
    value: float | int | str
    unit: str
    text: str


def _voigt(stress: Sequence[Sequence[float]]) -> list[float]:
    s = stress
    return [s[0][0], s[1][1], s[2][2], s[1][2], s[0][2], s[0][1]]


def results_table(data: Mapping[str, Any]) -> list[ResultRow]:
    """Summary rows from a results mapping (:meth:`PwResults.to_dict`, or a project's stored
    results JSON, which has the same keys plus the run's). Missing values give no row, so older
    records without ``nat`` or ``kinds`` simply show less."""
    rows: list[ResultRow] = []

    def add(label: str, value: float | int | str | None, unit: str, fmt: str = "") -> None:
        if value is None:
            return
        text = format(value, fmt) if fmt and not isinstance(value, str) else str(value)
        rows.append(ResultRow(label, value, unit, text))

    energy = data.get("energy_ev")
    add("Total energy", energy, "eV", ".6f")
    nat = data.get("nat")
    if energy is not None and nat:
        add("Energy per atom", float(energy) / int(nat), "eV", ".6f")
    if data.get("converged") is False:
        add("SCF", "not converged: the values are not reliable", "")
    if data.get("homo_ev") is None:
        add("Fermi energy", data.get("fermi_ev"), "eV", ".4f")
    else:
        add("Highest occupied level", data.get("homo_ev"), "eV", ".4f")
        add("Lowest unoccupied level", data.get("lumo_ev"), "eV", ".4f")
        add("Band gap", data.get("gap_ev"), "eV", ".4f")
    add("Max force", data.get("max_force_ev_ang"), "eV/Å", ".6f")
    add("Pressure (QE's P)", data.get("pressure_gpa"), "GPa", ".4f")
    stress = data.get("stress_gpa")
    if stress is not None:
        voigt = _voigt(stress)
        add(
            "Stress xx yy zz yz xz xy (tensile +)",
            "  ".join(f"{v:.3f}" for v in voigt),
            "GPa",
        )
    add("Total magnetization", data.get("total_magnetization"), "μB/cell", ".4f")
    add("Absolute magnetization", data.get("absolute_magnetization"), "μB/cell", ".4f")
    sites = data.get("site_magnetizations")
    if sites:
        kinds = data.get("kinds") or [f"#{i + 1}" for i in range(len(sites))]
        add(
            "Site moments",
            ", ".join(f"{k} {m:+.3f}" for k, m in zip(kinds, sites, strict=False)),
            "μB",
        )
    steps = data.get("steps") or []
    if len(steps) > 1:
        add("Ionic steps", len(steps), "", "d")
    add("SCF iterations", data.get("n_scf_steps"), "", "d")
    add("Symmetry operations", data.get("nsym"), "", "d")
    add("Functional", data.get("functional"), "")
    add("Wall time", data.get("wall_time_s"), "s", ".1f")
    add("QE version", data.get("qe_version"), "")
    _electronic_rows(data.get("electronic") or {}, add)
    add("Analysis", data.get("analysis_error"), "")
    return rows


def _electronic_rows(e: Mapping[str, Any], add: Callable[..., None]) -> None:
    """Rows of a workflow step's analysis (``core.workflow.analysis``)."""
    kind = e.get("kind")
    if kind == "bands":
        add("Fermi energy (bands run)", e.get("fermi_ev"), "eV", ".4f")
        if e.get("metal"):
            add("Band gap", "none: bands cross the Fermi energy", "")
            return
        nature = "direct" if e.get("direct") else "indirect"
        add(f"Band gap ({nature}, along the path)", e.get("gap_ev"), "eV", ".4f")
        if not e.get("direct"):
            add("Smallest direct gap", e.get("direct_gap_ev"), "eV", ".4f")
        for edge, name in (("vbm", "Valence band maximum"), ("cbm", "Conduction band minimum")):
            value = e.get(f"{edge}_ev")
            if value is not None:
                at = e.get(f"{edge}_label")
                add(name + (f" (at {at})" if at else ""), value, "eV", ".4f")
    elif kind == "dos":
        at = e.get("dos_at_fermi")
        if at:
            add("DOS at the Fermi energy", "  ".join(f"{v:.4f}" for v in at), "states/eV")
    elif kind == "pdos":
        add("Spilling parameter", e.get("spilling"), "", ".4f")
        charges = e.get("charges") or []
        if charges:
            add(
                "Löwdin charges",
                ", ".join(f"{c.get('element', '')}{c['atom']} {c['total']:.3f}" for c in charges),
                "e",
            )
    elif kind == "work_function" and e.get("sides"):  # dipole-corrected: one per surface
        for name, side in e["sides"].items():
            add(f"Work function ({name})", side.get("work_function_ev"), "eV", ".4f")
        for name, side in e["sides"].items():
            add(f"Vacuum level ({name})", side.get("vacuum_level_ev"), "eV", ".4f")
            add(f"Vacuum level spread ({name})", side.get("spread_ev"), "eV", ".4f")
    elif kind == "work_function":
        add("Work function", e.get("work_function_ev"), "eV", ".4f")
        add("Vacuum level", e.get("vacuum_level_ev"), "eV", ".4f")
        add("Vacuum level spread", e.get("spread_ev"), "eV", ".4f")
    elif kind == "volume" and e.get("integral") is not None:
        label = "Electrons in the cell" if e.get("quantity") == "density" else "Integrated moment"
        add(label, e.get("integral"), "e" if e.get("quantity") == "density" else "μB", ".4f")


__all__ = ["PwResults", "ResultRow", "ResultsError", "read_pw_xml", "results_table"]
