# SPDX-License-Identifier: GPL-3.0-or-later
"""Phonons by density-functional perturbation theory (M6 WP1): ``ph.x`` on a uniform q-mesh,
``q2r.x`` (interatomic force constants) and ``matdyn.x`` (dispersion along a path, DOS).

Facts from QE 7.5's sources (``PHonon/PH``):

- With ``ldisp``, ph.x computes ε∞ and the Born charges at Γ by itself for fixed occupations
  (``prepare_q.f90``); with smearing or tetrahedra it treats the system as a metal, and there is
  no LO–TO splitting.
- matdyn.x takes the direction of the non-analytic term at Γ from the neighbouring q-point: the
  previous one, or the next one if the previous is Γ too. A path through Γ therefore lists it
  twice (:func:`dispersion_points`): once for each side, and for a segment that starts at Γ after
  a break, the first of the two is only there to be skipped.
- The acoustic sum rule must be the same in q2r.x (``zasr``) and matdyn.x (``asr``).

Frequencies are in cm⁻¹, as QE prints them; imaginary ones are negative.
"""

from __future__ import annotations

import dataclasses
import re
import xml.etree.ElementTree as ElementTree
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pwgui.core.qe.fortran import format_value
from pwgui.core.qe.hp import META_GGAS
from pwgui.core.qe.kpath import KPath
from pwgui.core.qe.kpoints import KGamma, mesh_from_spacing
from pwgui.core.qe.options import PostOptions
from pwgui.core.qe.pw_input import DEFAULT_OUTDIR, DEFAULT_PREFIX, PwCalculation
from pwgui.core.qe.pw_rules import is_hybrid
from pwgui.core.qe.validate import Issue
from pwgui.core.structure.model import Structure
from pwgui.errors import PwguiError
from pwgui.units import C_SI, ELECTRONVOLT_SI, H_PLANCK_SI, K_BOLTZMANN_EV

#: pw.x conv_thr (Ry) below ph.x: the response needs an accurate ground state
SCF_CONV_THR_RY = 1e-12
#: acoustic sum rules q2r.x and matdyn.x both know
SUM_RULES = ("crystal", "simple", "no")
#: a frequency below this (cm⁻¹) is an instability, not interpolation noise next to Γ
IMAGINARY_CM1 = -5.0
#: share of the DOS at imaginary frequencies above which there are no harmonic thermodynamics
MAX_IMAGINARY_WEIGHT = 0.01
#: 1 cm⁻¹ in eV
CM1_EV = H_PLANCK_SI * C_SI * 100.0 / ELECTRONVOLT_SI


class PhononError(PwguiError):
    """Phonons that cannot be set up or read."""


# ====================================================================== setup
def phonon_root(calc: PwCalculation) -> PwCalculation:
    """``calc`` with ``conv_thr`` at most :data:`SCF_CONV_THR_RY`."""
    params = {namelist: dict(values) for namelist, values in calc.params().items()}
    electrons = params.setdefault("electrons", {})
    conv = electrons.get("conv_thr")
    if isinstance(conv, int | float) and conv <= SCF_CONV_THR_RY:
        return calc
    electrons["conv_thr"] = SCF_CONV_THR_RY
    return dataclasses.replace(calc, parameters=params)


def q_mesh(structure: Structure, post: PostOptions) -> tuple[int, int, int]:
    return mesh_from_spacing(structure.cell, post.phonon_qspacing, structure.pbc)


def is_metal(calc: PwCalculation) -> bool:
    """Whether ph.x treats ``calc`` as a metal: smearing and every tetrahedron method."""
    occupations = str(calc.get("system", "occupations", "fixed")).lower()
    return occupations == "smearing" or occupations.startswith("tetrahedra")


def magnetic_spinors(calc: PwCalculation) -> bool:
    """A noncollinear run with starting moments: pw.x then has a magnetization to break time
    reversal. Without them it is a spin–orbit run of a nonmagnetic material."""
    spinors = calc.params().get("system", {}).get("noncolin") is True
    return spinors and any(calc.per_kind.get("starting_magnetization", {}).values())


def cutoff_2d(calc: PwCalculation) -> bool:
    return str(calc.get("system", "assume_isolated", "none")).lower() == "2d"


def unsupported(calc: PwCalculation, molecule: bool = False) -> Issue | None:
    """What excludes phonons whatever their settings (``phq_readin.f90``, or not built yet);
    ``molecule``: the vibrations at Γ (core.qe.vibrations)."""
    system = calc.params().get("system", {})
    dft = str(system.get("input_dft", "") or "").lower()
    if not molecule and not any(calc.structure.pbc):
        return Issue(
            "error",
            "phonon.molecule",
            "Phonon dispersions need a periodic structure: for a molecule choose Vibrations.",
            "structure",
        )
    if magnetic_spinors(calc):
        return Issue(
            "error",
            "phonon.noncollinear",
            "Phonons of noncollinear magnets are not supported by PWGui: remove the magnetic "
            "moments (spin–orbit coupling alone is supported) or use collinear spin.",
            "system.noncolin",
        )
    if dft and is_hybrid(dft):
        return Issue(
            "error",
            "phonon.hybrid",
            f"ph.x does not support hybrid functionals ({dft}): use the semilocal one.",
            "system.input_dft",
        )
    if dft in META_GGAS:
        return Issue(
            "error",
            "phonon.meta_gga",
            f"ph.x does not support meta-GGA functionals ({dft}).",
            "system.input_dft",
        )
    return None


def phonon_issues(scf: PwCalculation, post: PostOptions, molecule: bool = False) -> list[Issue]:
    """ph.x's refusals of ``scf`` (QE 7.5 ``phq_readin.f90``) and settings to reconsider."""
    issues: list[Issue] = []

    def add(level: str, code: str, message: str, where: str) -> None:
        issues.append(Issue(level, code, message, where))  # type: ignore[arg-type]

    blocked = unsupported(scf, molecule)
    if blocked is not None:
        issues.append(blocked)
    system = scf.params().get("system", {})
    occupations = str(system.get("occupations", "fixed")).lower()
    if occupations == "tetrahedra":
        add(
            "error",
            "phonon.tetrahedra",
            "ph.x does not implement Blöchl's tetrahedra: use tetrahedra_opt, smearing (metals) "
            "or fixed occupations.",
            "system.occupations",
        )
    if occupations == "from_input":
        add(
            "error",
            "phonon.occupations",
            "ph.x refuses occupations = 'from_input'.",
            "system.occupations",
        )
    if isinstance(scf.kpoints, KGamma) and not molecule:
        add(
            "error",
            "phonon.gamma",
            "Phonons on a q-mesh cannot start from a Γ-only (gamma tricks) run: use a k-point "
            "mesh.",
            "kpoints",
        )
    if str(system.get("constrained_magnetization", "none")).lower() != "none":
        add(
            "error",
            "phonon.constrained",
            "ph.x does not support constrained magnetization.",
            "system.constrained_magnetization",
        )
    if "tot_magnetization" in system and is_metal(scf):
        add(
            "error",
            "phonon.two_fermi",
            "ph.x does not support a fixed total magnetization with smearing or tetrahedra (two "
            "Fermi energies): remove tot_magnetization.",
            "system.tot_magnetization",
        )
    if str(system.get("vdw_corr", "none")).lower() in ("ts", "ts-vdw", "tkatchenko-scheffler"):
        add(
            "error",
            "phonon.ts_vdw",
            "ph.x does not support the Tkatchenko–Scheffler correction: use DFT-D3 or DFT-D2.",
            "system.vdw_corr",
        )
    if scf.hubbard is not None and any(scf.hubbard.u.values()):
        if scf.hubbard.projector != "atomic":
            add(
                "error",
                "phonon.projector",
                f"ph.x implements DFT+U with atomic projectors only, not "
                f"{scf.hubbard.projector}: choose atomic (U depends on the projectors).",
                "hubbard",
            )
        kinds = [kind for kind, _ in scf.hubbard.u]
        for kind in sorted({k for k in kinds if kinds.count(k) > 1}):
            add(
                "error",
                "phonon.two_channels",
                f"Kind {kind} has two Hubbard manifolds; ph.x supports one per kind.",
                f"kind:{kind}",
            )
    if is_metal(scf):
        add(
            "warning",
            "phonon.metal",
            "With smearing or tetrahedra ph.x treats the system as a metal: no dielectric "
            "constant, no Born charges and no LO–TO splitting. For an insulator choose fixed "
            "occupations.",
            "system.occupations",
        )
    elif not molecule and sum(map(bool, scf.structure.pbc)) == 2 and not cutoff_2d(scf):
        add(
            "warning",
            "phonon.cutoff_2d",
            "The LO–TO splitting of a 2D insulator needs the 2D Coulomb cutoff: set "
            "assume_isolated = '2D' (Expert), or the branches near Γ are those of a stack of "
            "layers.",
            "system.assume_isolated",
        )
    for value, name, label in (
        (post.phonon_qspacing, "qspacing", "q-spacing"),
        (post.phonon_dos_qspacing, "dos_qspacing", "q-spacing of the DOS"),
        (post.phonon_tr2, "tr2", "threshold tr2_ph"),
    ):
        if not value > 0:
            add(
                "error",
                f"phonon.{name}",
                f"The phonon {label} must be positive, got {value:g}.",
                f"phonon.{name}",
            )
    if post.phonon_mixing is not None and not 0 < post.phonon_mixing <= 1:
        add(
            "error",
            "phonon.mixing",
            f"ph.x's mixing must be between 0 and 1, got {post.phonon_mixing:g}.",
            "phonon.mixing",
        )
    if post.phonon_asr not in SUM_RULES:
        add(
            "error",
            "phonon.asr",
            f"Sum rule {post.phonon_asr!r} is not one of {', '.join(SUM_RULES)}.",
            "phonon.asr",
        )
    return issues


# ====================================================================== inputs
def file_names(prefix: str = DEFAULT_PREFIX) -> dict[str, str]:
    """The files the three programs hand over, by the variable that names them."""
    return {
        "fildyn": f"{prefix}.dyn",
        "flfrc": f"{prefix}.fc",
        "flfrq": f"{prefix}.freq",
        "flvec": f"{prefix}.modes",
        "fldos": f"{prefix}.phdos",
    }


def _prefix(scf: PwCalculation) -> str:
    return str(scf.get("control", "prefix", DEFAULT_PREFIX))


def namelist_text(
    name: str, managed: Mapping[str, Any], values: Mapping[str, Any], extra: Mapping[str, Any]
) -> str:
    """One namelist: PWGui's managed variables, its other values, then the user's ``extra``."""
    extra = {k.lower(): v for k, v in extra.items()}
    for key in extra:
        if key in managed:
            raise PhononError(
                f"{key} is set by PWGui: it ties the phonon steps together. Remove it from the "
                "parameters."
            )
    merged = {**managed, **values, **extra}
    lines = [f"&{name}", *(f"  {k} = {format_value(v)}" for k, v in merged.items()), "/"]
    return "\n".join(lines) + "\n"


def _saved(outdir: Path, prefix: str) -> Path:
    """Where ph.x keeps what it finished: one file per q-point and representation."""
    return outdir / "_ph0" / f"{prefix}.phsave"


def can_recover(outdir: Path, prefix: str) -> bool:
    """Whether an earlier ph.x left finished work in ``outdir`` that ``recover`` can use. A file
    cut off when the run was killed must not stop the next one: then it starts anew."""
    saved = _saved(outdir, prefix)
    if not (saved / "control_ph.xml").is_file() or not (saved / "status_run.xml").is_file():
        return False
    return all(_complete_xml(f) for f in saved.glob("*.xml") if not f.name.startswith("dynmat."))


def _complete_xml(path: Path) -> bool:
    try:
        ElementTree.parse(path)
    except (OSError, ElementTree.ParseError):
        return False
    return True


def clear_restart_files(outdir: Path) -> None:
    """Prepare ``outdir`` for ``recover``: drop the half-done representation (ph.x's
    ``*.recover*``, tied to the number of processes and perhaps cut off) and unreadable
    ``dynmat`` files. ph.x computes those representations again."""
    for path in (outdir / "_ph0").glob("*.recover*"):
        path.unlink()
    for path in (outdir / "_ph0").glob("*.phsave/dynmat.*.xml"):
        if not _complete_xml(path):
            path.unlink()


def ph_text(
    scf: PwCalculation,
    post: PostOptions,
    outdir: str,
    extra: Mapping[str, Any] | None = None,
    recover: bool = False,
) -> str:
    """``ph.in``: a title line, then ``&INPUTPH``. ε∞ and Z* need no flag (see above).
    ``recover`` continues an interrupted run."""
    nq = q_mesh(scf.structure, post)
    managed = {
        "prefix": _prefix(scf),
        "outdir": outdir or DEFAULT_OUTDIR,
        "fildyn": file_names(_prefix(scf))["fildyn"],
        "ldisp": True,
        "nq1": nq[0],
        "nq2": nq[1],
        "nq3": nq[2],
    }
    if recover:
        managed["recover"] = True
    title = f"Phonons on a {nq[0]}x{nq[1]}x{nq[2]} q-mesh\n"
    return title + namelist_text("INPUTPH", managed, scf_values(post), extra or {})


def scf_values(post: PostOptions) -> dict[str, float]:
    """The settings of ph.x's own self-consistency."""
    values = {"tr2_ph": float(post.phonon_tr2)}
    if post.phonon_mixing is not None:
        values["alpha_mix(1)"] = float(post.phonon_mixing)
    return values


@dataclass(frozen=True)
class PhProgress:
    """How far ph.x got: the q-point and representation it works on (1-based)."""

    q: int
    n_q: int | None  # None: the list of q-points was not seen
    irrep: int | None = None  # None: before the first representation (bands, electric field)
    n_irreps: int | None = None

    def text(self) -> str:
        out = f"q-point {self.q}" + (f" of {self.n_q}" if self.n_q else "")
        if self.irrep is not None:
            out += f", representation {self.irrep}"
            out += f" of {self.n_irreps}" if self.n_irreps else ""
        return out


class PhOutParser:
    """Follow ``ph.out`` line by line. A resumed ph.x does not list the q-points again and may
    skip finished ones, so feed the earlier attempts' output first."""

    _COUNT = re.compile(r"^\s*\(\s*(\d+)\s*q-points\):")
    _POINT = re.compile(r"^\s*(\d+)((?:\s+-?\d+\.\d{9}){3})\s*$")
    _Q = re.compile(r"^\s*Calculation of q =((?:\s*-?\d+\.\d+){3})")
    _IRREPS = re.compile(r"^\s*There are\s+(\d+)\s+irreducible representations")
    _IRREP = re.compile(r"^\s*Representation #\s*(\d+)\s+modes? #")

    def __init__(self) -> None:
        self.progress: PhProgress | None = None
        self._n_q: int | None = None
        self._points: dict[int, tuple[float, ...]] = {}

    def feed(self, line: str) -> None:
        if m := self._COUNT.match(line):
            self._n_q = int(m[1])
        elif self._n_q and self.progress is None and (m := self._POINT.match(line)):
            self._points[int(m[1])] = tuple(float(x) for x in m[2].split())
        elif m := self._Q.match(line):
            q = tuple(float(x) for x in re.findall(r"-?\d+\.\d+", m[1]))
            self.progress = PhProgress(self._index(q), self._n_q)
        elif self.progress is None:
            return
        elif m := self._IRREPS.match(line):
            self.progress = dataclasses.replace(self.progress, n_irreps=int(m[1]))
        elif m := self._IRREP.match(line):
            self.progress = dataclasses.replace(self.progress, irrep=int(m[1]))

    def text(self) -> str:
        return self.progress.text() if self.progress is not None else ""

    def _index(self, q: tuple[float, ...]) -> int:
        for i, point in self._points.items():
            if all(abs(a - b) < 1e-5 for a, b in zip(q, point, strict=True)):
                return i
        return self.progress.q + 1 if self.progress is not None else 1


def q2r_text(
    scf: PwCalculation, post: PostOptions, ph_dir: str, extra: Mapping[str, Any] | None = None
) -> str:
    names = file_names(_prefix(scf))
    managed: dict[str, Any] = {
        "fildyn": f"{ph_dir}/{names['fildyn']}",
        "flfrc": names["flfrc"],
        "zasr": post.phonon_asr,
    }
    if cutoff_2d(scf):
        managed["loto_2d"] = True
    return namelist_text("INPUT", managed, {}, extra or {})


def _matdyn_common(scf: PwCalculation, post: PostOptions, q2r_dir: str) -> dict[str, Any]:
    managed: dict[str, Any] = {
        "flfrc": f"{q2r_dir}/{file_names(_prefix(scf))['flfrc']}",
        "asr": post.phonon_asr,
    }
    if cutoff_2d(scf):
        managed["loto_2d"] = True
    return managed


@dataclass(frozen=True, eq=False)
class DispersionPoints:
    """The q-list matdyn.x gets for a path. ``keep`` marks the points to plot, ``distances``
    (Å⁻¹, with 2π) their place on the path; Γ inside a segment is there twice."""

    q: NDArray[np.float64]  # (n, 3) crystal coordinates
    distances: NDArray[np.float64]
    keep: NDArray[np.bool_]
    segments: NDArray[np.int_]  # the path segment of each point


def dispersion_points(path: KPath) -> DispersionPoints:
    points, distances = path.kpoints(), path.distances()
    breaks = path.breaks()
    rows: list[tuple[NDArray[np.float64], float, bool, int]] = []
    segment = 0
    for i, (q, x) in enumerate(zip(points, distances, strict=True)):
        starts = i == 0 or i - 1 in breaks
        ends = i == len(points) - 1 or i in breaks
        if starts and i > 0:
            segment += 1
        gamma = bool(np.all(np.abs(q) < 1e-9))
        if gamma and i > 0 and not ends:
            # after a break the first copy would get the direction of the jump: not plotted
            rows.append((q, float(x), not starts, segment))
        rows.append((q, float(x), True, segment))
    return DispersionPoints(
        np.array([r[0] for r in rows], float),
        np.array([r[1] for r in rows], float),
        np.array([r[2] for r in rows], bool),
        np.array([r[3] for r in rows], int),
    )


def dispersion_text(
    scf: PwCalculation,
    post: PostOptions,
    q2r_dir: str,
    path: KPath,
    extra: Mapping[str, Any] | None = None,
) -> str:
    """``matdyn.in`` for the frequencies and displacements along ``path``."""
    names = file_names(_prefix(scf))
    managed = {
        **_matdyn_common(scf, post, q2r_dir),
        "flfrq": names["flfrq"],
        "flvec": names["flvec"],
        "q_in_cryst_coord": True,
    }
    q = dispersion_points(path).q + 0.0  # no "-0.0"
    rows = [f"{a:.10f} {b:.10f} {c:.10f}" for a, b, c in q]
    return (
        namelist_text("INPUT", managed, {}, extra or {}) + "\n".join([str(len(rows)), *rows]) + "\n"
    )


def dos_mesh(structure: Structure, post: PostOptions) -> tuple[int, int, int]:
    return mesh_from_spacing(structure.cell, post.phonon_dos_qspacing, structure.pbc)


def dos_text(
    scf: PwCalculation, post: PostOptions, q2r_dir: str, extra: Mapping[str, Any] | None = None
) -> str:
    """``matdyn.in`` for the phonon DOS (tetrahedra on a dense interpolated q-mesh)."""
    nk = dos_mesh(scf.structure, post)
    managed = {
        **_matdyn_common(scf, post, q2r_dir),
        "dos": True,
        "fldos": file_names(_prefix(scf))["fldos"],
        "flfrq": " ",
        "flvec": " ",
        "nk1": nk[0],
        "nk2": nk[1],
        "nk3": nk[2],
    }
    return namelist_text("INPUT", managed, {"deltae": float(post.phonon_dos_step_cm1)}, extra or {})


# ====================================================================== results
_FREQ = re.compile(r"freq\s*\(\s*\d+\)\s*=\s*(\S+)\s*\[THz\]\s*=\s*(\S+)\s*\[cm-1\]")


def read_frequencies(path: Path) -> NDArray[np.float64]:
    """(nq, 3·nat) frequencies in cm⁻¹ from matdyn.x's ``flvec`` file (6 decimals; ``flfrq`` has
    4)."""
    rows: list[list[float]] = []
    try:
        for line in path.read_text().splitlines():
            if line.lstrip().startswith("q ="):
                rows.append([])
            elif (m := _FREQ.search(line)) is not None:
                rows[-1].append(float(m.group(2)))
    except (OSError, ValueError, IndexError) as exc:
        raise PhononError(f"{path}: cannot read the frequencies ({exc}).") from None
    if not rows or not rows[0] or len({len(r) for r in rows}) != 1:
        raise PhononError(f"{path}: incomplete frequencies. Did matdyn.x finish?")
    return np.array(rows, float)


@dataclass(frozen=True, eq=False)
class PhononDos:
    """States per cm⁻¹ and cell; ``partial`` has one column per atom."""

    frequencies: NDArray[np.float64]
    total: NDArray[np.float64]
    partial: NDArray[np.float64]


def read_phonon_dos(path: Path) -> PhononDos:
    try:
        data = np.array(
            [
                [float(x) for x in line.split()]
                for line in path.read_text().splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ],
            float,
        )
    except (OSError, ValueError) as exc:
        raise PhononError(f"{path}: cannot read the phonon DOS ({exc}).") from None
    if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] < 3:
        raise PhononError(f"{path}: no phonon DOS. Did matdyn.x finish?")
    return PhononDos(data[:, 0], data[:, 1], data[:, 2:])


def read_displacements(path: Path, index: int) -> NDArray[np.complex128]:
    """The displacements (modes, nat, 3) of the ``index``-th q-point in matdyn.x's ``flvec``
    file. The file can be large: only that q-point is parsed."""
    rows: list[list[float]] = []
    modes, seen = 0, -1
    try:
        with path.open() as lines:
            for line in lines:
                text = line.strip()
                if text.startswith("q ="):
                    seen += 1
                    if seen > index:
                        break
                elif seen == index and text.startswith("freq"):
                    modes += 1
                elif seen == index and text.startswith("("):
                    rows.append([float(x) for x in text.strip("() ").split()])
        if not modes or 3 * len(rows) != modes**2:  # 3 nat modes of nat rows
            raise ValueError(f"no complete q-point {index + 1}")
        values = np.array(rows, float).reshape(modes, -1, 6)
    except (OSError, ValueError) as exc:
        raise PhononError(f"{path}: cannot read the displacements ({exc}).") from None
    return np.asarray(values[..., ::2] + 1j * values[..., 1::2], complex)


@dataclass(frozen=True, eq=False)
class Dielectric:
    """ε∞ and the Born effective charges (e) of an insulator, as q2r.x stored them."""

    epsilon: NDArray[np.float64]  # (3, 3)
    born: NDArray[np.float64]  # (nat, 3, 3): electric field, then displacement


def read_dielectric(path: Path) -> Dielectric | None:
    """ε∞ and Z* from q2r.x's force-constant file (``readfc`` in matdyn.f90); None if it has
    none (a metal)."""
    try:
        lines = path.read_text().splitlines()
        ntyp, nat, ibrav = (int(x) for x in lines[0].split()[:3])
        i = 1 + (3 if ibrav == 0 else 0) + ntyp + nat
        if lines[i].split()[0].upper() != "T":
            return None
        epsilon = np.array([[float(x) for x in lines[i + 1 + r].split()] for r in range(3)])
        born = np.array(
            [
                [[float(x) for x in lines[i + 5 + 4 * a + r].split()] for r in range(3)]
                for a in range(nat)
            ]
        )
    except (OSError, ValueError, IndexError) as exc:
        raise PhononError(f"{path}: cannot read the force constants' header ({exc}).") from None
    if epsilon.shape != (3, 3) or born.shape != (nat, 3, 3):
        raise PhononError(f"{path}: malformed dielectric tensor or Born charges.")
    return Dielectric(epsilon, born)


_MEAN_CHARGE = re.compile(r"Mean Z\*:\s*([-+.\d]+)")


def charge_sum(directory: Path) -> float | None:
    """The sum of the Born charges per atom (e) as ph.x computed them, before any sum rule: 0 but
    for its errors, above all a coarse k-mesh of the SCF. Then the cell behaves as if charged, and
    ph.x's potentials have a false part that grows as 1/q. None for a metal.

    q2r.x's file cannot tell: it has the sum rule imposed. A resumed ph.x prints the charges in
    its first output only."""
    for path in sorted(directory.glob("ph*.out")):
        _, found, rest = path.read_text(errors="replace").partition(
            "without acoustic sum rule applied"
        )
        charges = [float(x) for x in _MEAN_CHARGE.findall(rest.partition("Effective charges")[0])]
        if found and charges:
            return sum(charges) / len(charges)
    return None


#: modes below this (cm⁻¹) are the crystal's translations: they have no free energy
MIN_MODE_CM1 = 1e-3


@dataclass(frozen=True, eq=False)
class Thermodynamics:
    """Harmonic vibrational thermodynamics per cell (eV, eV/K) at ``temperatures`` (K)."""

    temperatures: NDArray[np.float64]
    free_energy: NDArray[np.float64]  # F_vib, zero-point energy included
    energy: NDArray[np.float64]
    entropy: NDArray[np.float64]
    heat_capacity: NDArray[np.float64]
    zero_point: float


def _weights(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Trapezoidal integration weights."""
    d = np.diff(x)
    return np.asarray((np.append(d, 0.0) + np.insert(d, 0, 0.0)) / 2, dtype=float)


def imaginary_weight(dos: PhononDos) -> float:
    """Share of the modes at frequencies below :data:`IMAGINARY_CM1`."""
    modes = dos.total * _weights(dos.frequencies)
    total = float(modes.sum())
    if not total > 0:
        raise PhononError("The phonon DOS is empty.")
    return float(modes[dos.frequencies < IMAGINARY_CM1].sum()) / total


def thermodynamics(dos: PhononDos, temperatures: ArrayLike) -> Thermodynamics:
    """Harmonic F, U, S and C_v from the phonon DOS, normalized to 3 modes per atom.

    Raises PhononError when more than :data:`MAX_IMAGINARY_WEIGHT` of the modes are imaginary:
    the harmonic crystal is then unstable and has no free energy."""
    weights = dos.total * _weights(dos.frequencies)
    imaginary_weight(dos)  # refuses an empty DOS
    return mode_thermodynamics(dos.frequencies, weights, dos.partial.shape[1], temperatures)


def mode_thermodynamics(
    frequencies_cm1: NDArray[np.float64],
    weights: NDArray[np.float64],
    nat: int,
    temperatures: ArrayLike,
) -> Thermodynamics:
    """The same from modes and their weights, for example those of a mesh of q-points."""
    share = float(weights[frequencies_cm1 < IMAGINARY_CM1].sum() / weights.sum())
    if share > MAX_IMAGINARY_WEIGHT:
        raise PhononError(
            f"{100 * share:.1f} % of the phonon modes are imaginary: the structure is not at a "
            "minimum, so it has no harmonic free energy. Relax it (or lower its symmetry)."
        )
    keep = (frequencies_cm1 > MIN_MODE_CM1) & (weights > 0)
    energy = frequencies_cm1[keep] * CM1_EV
    modes = weights[keep] * (3 * nat / weights[keep].sum())
    zero_point = float((modes * energy).sum() / 2)
    t = np.atleast_1d(np.asarray(temperatures, float))
    f, u, s, c = (np.zeros(len(t)) for _ in range(4))
    f[:] = u[:] = zero_point
    for i, temperature in enumerate(t):
        if temperature <= 0:
            continue
        kt = K_BOLTZMANN_EV * temperature
        x = energy / kt
        decay = np.exp(-x)
        occupation = decay / -np.expm1(-x)
        f[i] += kt * float((modes * np.log(-np.expm1(-x))).sum())
        u[i] += float((modes * energy * occupation).sum())
        s[i] = (u[i] - f[i]) / temperature
        c[i] = K_BOLTZMANN_EV * float((modes * x**2 * occupation * (1 + occupation)).sum())
    return Thermodynamics(t, f, u, s, c, zero_point)


__all__ = [
    "CM1_EV",
    "IMAGINARY_CM1",
    "MAX_IMAGINARY_WEIGHT",
    "SCF_CONV_THR_RY",
    "SUM_RULES",
    "Dielectric",
    "DispersionPoints",
    "PhononDos",
    "PhononError",
    "Thermodynamics",
    "charge_sum",
    "dispersion_points",
    "dispersion_text",
    "dos_mesh",
    "dos_text",
    "file_names",
    "imaginary_weight",
    "is_metal",
    "ph_text",
    "phonon_issues",
    "phonon_root",
    "q2r_text",
    "q_mesh",
    "read_dielectric",
    "read_frequencies",
    "read_phonon_dos",
    "thermodynamics",
    "unsupported",
]
