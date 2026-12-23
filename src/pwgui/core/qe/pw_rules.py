# SPDX-License-Identifier: GPL-3.0-or-later
"""pw.x input facts shared by the GUI and (from M0 WP6) the input writer and validator."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from pwgui.units import KBAR_TO_GPA, RY_BOHR_TO_EV_ANG, RY_EV

#: Variables the writer computes (lower case). Users must not set them: PWGui writes cells with
#: ``ibrav=0`` + ``CELL_PARAMETERS``, so the ibrav-based cell descriptions are excluded too.
MANAGED_VARIABLES = frozenset(
    {"ibrav", "nat", "ntyp", "pseudo_dir", "celldm", "a", "b", "c", "cosab", "cosac", "cosbc"}
)

#: calculation types for which pw.x reads &IONS / &CELL
IONS_CALCULATIONS = frozenset({"relax", "md", "vc-relax", "vc-md"})
CELL_CALCULATIONS = frozenset({"vc-relax", "vc-md"})


#: QE hybrid functionals (``input_dft``, upper case) → the semilocal functional they are built on,
#: as a pseudopotential label (see ``normalize_functional``). From QE 7.5 ``XClib``
#: (``qe_dft_list.f90``, ``dft_setting_routines.f90``: the names that set ``exx_fraction``).
#: HF and OEP have no semilocal parent and are left out.
HYBRID_PARENTS: Mapping[str, str] = {
    "PBE0": "PBE",
    "HSE": "PBE",
    "GAUP": "PBE",
    "GAUPBE": "PBE",
    "PBE-AH": "PBE",
    "PBESOL-AH": "PBEsol",
    "B86BPBEX": "B86bPBE",
    "B3LYP": "BLYP",
    "B3LYP-V1R": "BLYP",
    "X3LYP": "BLYP",
    "BHAHLYP": "BLYP",
    "BHANDHLYP": "BLYP",
    "SCAN0": "SCAN",
}


def hybrid_parent(input_dft: str) -> str | None:
    """The semilocal functional a hybrid ``input_dft`` is built on (``pbe0`` → ``PBE``), else None.

    Using that functional's pseudopotentials is standard practice: hybrid-consistent
    pseudopotentials are research-only, and QE's ld1.x cannot generate them.
    """
    return HYBRID_PARENTS.get(input_dft.strip().upper())


def functional_kind(name: str) -> str:
    """``semilocal`` (LDA, GGA), ``hybrid``, ``meta-GGA`` or ``van der Waals`` (nonlocal
    correlation) for an ``input_dft`` or a pseudopotential's functional."""
    text = name.upper().replace("-", "").replace("_", "")
    if is_hybrid(name):
        return "hybrid"
    if any(x in text for x in ("SCAN", "TPSS", "M06L", "TB09", "MGGA")):
        return "meta-GGA"
    if any(x in text for x in ("VDW", "RVV10", "VV10")):
        return "van der Waals"
    return "semilocal"


def is_hybrid(input_dft: str) -> bool:
    """True for the hybrid functionals of :data:`HYBRID_PARENTS`."""
    return hybrid_parent(input_dft) is not None


def hubbard_manifold(element: str) -> str:
    """The usual DFT+U manifold of an element (a suggestion, never a U value): the open d shell
    of transition metals (3d, 4d, 5d), 4f/5f for lanthanides and actinides, else the valence p
    (2p for O and N) or s shell."""
    from ase.data import atomic_numbers

    z = atomic_numbers.get(element, 0)
    if 21 <= z <= 30:
        return "3d"
    if 39 <= z <= 48:
        return "4d"
    if 58 <= z <= 71:
        return "4f"
    if z == 57 or 72 <= z <= 80:
        return "5d"
    if 90 <= z <= 103:
        return "5f"
    if z == 89:
        return "6d"
    period = next(n for n, last in enumerate((2, 10, 18, 36, 54, 86, 118), start=1) if z <= last)
    s_block = z in (1, 2, 3, 4, 11, 12, 19, 20, 37, 38, 55, 56, 87, 88)
    return f"{period}{'s' if s_block else 'p'}"


def is_managed(name: str) -> bool:
    """True for variables computed by PWGui (``celldm(1)`` counts as ``celldm``)."""
    return name.split("(", 1)[0].strip().lower() in MANAGED_VARIABLES


def namelists_read(parameters: Mapping[str, Mapping[str, Any]]) -> tuple[str, ...]:
    """Namelists pw.x reads for these parameters, in input order (upper case).

    &CONTROL, &SYSTEM and &ELECTRONS always; &IONS and &CELL depending on ``calculation``;
    &FCP and &RISM when ``lfcp`` / ``trism`` are enabled in &CONTROL.
    """
    control = {k.lower(): v for k, v in parameters.get("control", {}).items()}
    calculation = str(control.get("calculation", "scf")).strip("'\"").lower()
    names = ["CONTROL", "SYSTEM", "ELECTRONS"]
    if calculation in IONS_CALCULATIONS:
        names.append("IONS")
    if calculation in CELL_CALCULATIONS:
        names.append("CELL")
    if control.get("lfcp") is True:
        names.append("FCP")
    if control.get("trism") is True:
        names.append("RISM")
    return tuple(names)


#: pw.x defaults (QE 7.5 INPUT_PW) of the variables a run is checked against. ``press_conv_thr``
#: and ``nstep`` have no numeric default in the .def files (text only), hence this table.
PW_DEFAULTS: Mapping[str, Any] = {
    "conv_thr": 1e-6,  # Ry
    "electron_maxstep": 100,
    "etot_conv_thr": 1e-4,  # Ry
    "forc_conv_thr": 1e-3,  # Ry/bohr
    "press": 0.0,  # kbar
    "press_conv_thr": 0.5,  # kbar
}
#: ``nstep`` is 1 for these calculations and 50 for the others
SINGLE_STEP_CALCULATIONS = frozenset({"scf", "nscf", "bands"})


@dataclass(frozen=True)
class RunTargets:
    """What a run is checked against, in eV / Å / GPa: the thresholds a monitor draws.

    ``conv_thr_ev`` is pw.x's starting SCF threshold (on its "estimated scf accuracy"); during a
    relaxation pw.x tightens it as the forces drop (``ions.upscale``). ``forc_conv_thr_ev_ang``
    applies to every force component (BFGS), so a per-atom |F| below it is sufficient, not
    necessary."""

    calculation: str
    conv_thr_ev: float
    electron_maxstep: int
    nstep: int
    etot_conv_thr_ev: float | None = None  # relaxations only
    forc_conv_thr_ev_ang: float | None = None
    press_gpa: float | None = None  # variable-cell only
    press_conv_thr_gpa: float | None = None

    @property
    def relaxes(self) -> bool:
        return self.calculation in ("relax", "vc-relax")

    @property
    def moves_ions(self) -> bool:
        return self.calculation in IONS_CALCULATIONS

    @property
    def variable_cell(self) -> bool:
        return self.calculation in CELL_CALCULATIONS

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunTargets:
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in known})


def run_targets(parameters: Mapping[str, Mapping[str, Any]]) -> RunTargets:
    """The thresholds of a run with these parameters (pw.x defaults for what is not set)."""
    values: dict[str, Any] = {}
    for namelist in ("control", "electrons", "ions", "cell"):
        for key, section in parameters.items():
            if key.lower().lstrip("&") == namelist:
                values.update({k.lower(): v for k, v in section.items()})

    def get(name: str) -> Any:
        value = values.get(name)
        return PW_DEFAULTS[name] if value is None else value

    calculation = str(values.get("calculation", "scf")).strip("'\"").lower()
    nstep = values.get("nstep")
    if nstep is None:
        nstep = 1 if calculation in SINGLE_STEP_CALCULATIONS else 50
    relaxes = calculation in ("relax", "vc-relax")
    cell = calculation in CELL_CALCULATIONS
    return RunTargets(
        calculation=calculation,
        conv_thr_ev=float(get("conv_thr")) * RY_EV,
        electron_maxstep=int(get("electron_maxstep")),
        nstep=int(nstep),
        etot_conv_thr_ev=float(get("etot_conv_thr")) * RY_EV if relaxes else None,
        forc_conv_thr_ev_ang=(float(get("forc_conv_thr")) * RY_BOHR_TO_EV_ANG if relaxes else None),
        press_gpa=float(get("press")) * KBAR_TO_GPA if cell else None,
        press_conv_thr_gpa=float(get("press_conv_thr")) * KBAR_TO_GPA if cell else None,
    )
