# SPDX-License-Identifier: GPL-3.0-or-later
"""pw.x input model and deterministic writer.

A :class:`PwCalculation` is structure + pseudopotentials (by kind) + k-points + namelist
parameters. The writer computes the managed variables (``ibrav=0``, ``nat``, ``ntyp``,
``pseudo_dir``), writes the cell as ``CELL_PARAMETERS angstrom`` and positions in ``crystal``
coordinates with 10 decimals, and maps per-kind values to 1-based species indices. The same inputs
always give byte-identical text.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ase.data import atomic_masses

from pwgui.core.qe.fortran import format_value
from pwgui.core.qe.kpoints import KGamma, KList, KMesh, KPoints, mesh_from_spacing
from pwgui.core.qe.pseudos import PseudoInfo, common_directory, suggested_cutoffs
from pwgui.core.qe.pw_rules import namelists_read
from pwgui.core.qe.schema.model import ProgramSchema
from pwgui.core.qe.schema.registry import load_schema
from pwgui.core.qe.validate import Issue, has_errors
from pwgui.core.structure.model import Structure
from pwgui.errors import ValidationError

NAMELIST_ORDER = ("control", "system", "electrons", "ions", "cell", "fcp", "rism")
DEFAULT_PREFIX = "pwgui"
DEFAULT_OUTDIR = "./out"
POSITION_FORMAT = "{:16.10f}"


@dataclass(frozen=True)
class HubbardSpec:
    """HUBBARD card (QE ≥ 7.1 syntax). ``u`` maps (kind, manifold) → U in eV, e.g. ("Fe1", "3d")."""

    projector: str = "ortho-atomic"
    u: Mapping[tuple[str, str], float] = field(default_factory=dict)


@dataclass(frozen=True)
class PwCalculation:
    structure: Structure
    pseudos: Mapping[str, PseudoInfo]  # kind → pseudopotential
    kpoints: KPoints
    parameters: Mapping[str, Mapping[str, Any]]  # {"control": {...}, ...}; names case-insensitive
    per_kind: Mapping[str, Mapping[str, float]] = field(default_factory=dict)  # var → kind → value
    hubbard: HubbardSpec | None = None
    pseudo_dir: Path | None = None  # None → the common directory of the pseudo files
    qe_version: str | None = None  # selects the input schema; None → newest bundled

    # ------------------------------------------------------------------ helpers
    @property
    def schema(self) -> ProgramSchema:
        return load_schema("pw", self.qe_version)

    def params(self) -> dict[str, dict[str, Any]]:
        """Parameters with lower-case namelist and variable names (later duplicates win)."""
        out: dict[str, dict[str, Any]] = {}
        for namelist, values in self.parameters.items():
            section = out.setdefault(namelist.lower().lstrip("&"), {})
            for name, value in values.items():
                section[name.lower()] = value
        return out

    def get(self, namelist: str, name: str, default: Any = None) -> Any:
        return self.params().get(namelist.lower(), {}).get(name.lower(), default)

    @property
    def species(self) -> list[str]:
        """Kinds in ATOMIC_SPECIES order (first appearance in the structure)."""
        return self.structure.species

    def resolved_pseudo_dir(self) -> Path | None:
        if self.pseudo_dir is not None:
            return self.pseudo_dir
        return common_directory(self.pseudos[k] for k in self.species if k in self.pseudos)

    # ------------------------------------------------------------------ validation / output
    def validate(self) -> list[Issue]:
        from pwgui.core.qe.pw_checks import validate_pw

        return validate_pw(self)

    def to_text(self, force: bool = False) -> str:
        """The pw.x input. Raises ValidationError on error-level issues unless ``force``."""
        if not force:
            issues = self.validate()
            if has_errors(issues):
                errors = [i for i in issues if i.level == "error"]
                summary = "; ".join(i.message for i in errors[:3])
                more = f" (and {len(errors) - 3} more)" if len(errors) > 3 else ""
                raise ValidationError(f"The pw.x input has errors: {summary}{more}", issues)
        return _write(self)

    # ------------------------------------------------------------------ construction
    @classmethod
    def default_scf(
        cls,
        structure: Structure,
        pseudos: Mapping[str, PseudoInfo],
        kspacing: float = 0.2,
        qe_version: str | None = None,
    ) -> PwCalculation:
        """A sensible SCF: cutoffs from the pseudos, MV smearing, forces/stress, spin if moments.

        ``pseudos`` may be keyed by kind or by element (each kind then uses its element's file).
        """
        by_kind = pseudos_by_kind(structure, pseudos)
        cut = suggested_cutoffs(by_kind[k] for k in structure.species if k in by_kind)
        system: dict[str, Any] = {
            "ecutwfc": float(math.ceil(cut.ecutwfc)),
            "ecutrho": float(max(math.ceil(cut.ecutrho), 4 * math.ceil(cut.ecutwfc))),
            "occupations": "smearing",
            "smearing": "mv",
            "degauss": 0.01,
        }
        per_kind: dict[str, dict[str, float]] = {}
        start = starting_magnetization(structure, by_kind)
        if start:
            system["nspin"] = 2
            per_kind["starting_magnetization"] = start
        parameters = {
            "control": {
                "calculation": "scf",
                "prefix": DEFAULT_PREFIX,
                "outdir": DEFAULT_OUTDIR,
                "tprnfor": True,
                "tstress": True,
            },
            "system": system,
            "electrons": {"conv_thr": float(f"{1e-9 * structure.nat:.1g}")},
        }
        mesh = mesh_from_spacing(structure.cell, kspacing, structure.pbc)
        kpoints: KPoints = KGamma() if mesh == (1, 1, 1) and not any(structure.pbc) else KMesh(mesh)
        return cls(structure, by_kind, kpoints, parameters, per_kind, qe_version=qe_version)


def pseudos_by_kind(
    structure: Structure, pseudos: Mapping[str, PseudoInfo]
) -> dict[str, PseudoInfo]:
    """Expand an element- or kind-keyed mapping to every kind of the structure (kind wins)."""
    table = structure.kind_table()
    out: dict[str, PseudoInfo] = {}
    for kind in structure.species:
        info = pseudos.get(kind) or pseudos.get(table[kind])
        if info is not None:
            out[kind] = info
    return out


def starting_magnetization(
    structure: Structure, pseudos: Mapping[str, PseudoInfo]
) -> dict[str, float]:
    """Per-kind ``starting_magnetization`` from initial moments: m / Z_valence, clipped to ±1.

    Uses the first site of each kind (kinds with differing moments are a validation warning).
    Empty when the structure has no nonzero moments. Without a pseudo for a kind, the moment
    is assumed to be a full polarization of sign(m).
    """
    if structure.magmoms is None or not any(abs(m) > 1e-8 for m in structure.magmoms):
        return {}
    first: dict[str, float] = {}
    for kind, moment in zip(structure.kinds, structure.magmoms, strict=True):
        first.setdefault(kind, float(moment))
    out: dict[str, float] = {}
    for kind in structure.species:
        moment = first[kind]
        info = pseudos.get(kind)
        value = (
            moment / info.z_valence
            if info is not None and info.z_valence > 0
            else math.copysign(1.0, moment)
        )
        out[kind] = round(max(-1.0, min(1.0, value)), 4) if moment else 0.0
    return out


# ====================================================================== writer
def _namelist_lines(calc: PwCalculation, schema: ProgramSchema) -> list[str]:
    params = calc.params()
    written = [n.lower() for n in namelists_read(params)]
    species = calc.species
    pseudo_dir = calc.resolved_pseudo_dir()
    managed: dict[str, dict[str, Any]] = {
        "control": {"pseudo_dir": str(pseudo_dir) if pseudo_dir is not None else "./"},
        "system": {"ibrav": 0, "nat": calc.structure.nat, "ntyp": len(species)},
    }
    lines: list[str] = []
    for namelist in NAMELIST_ORDER:
        if namelist not in written:
            continue
        values: dict[str, Any] = {**params.get(namelist, {}), **managed.get(namelist, {})}
        nl_schema = schema.namelist(namelist)
        order = [v.name.lower() for v in nl_schema.variables] if nl_schema else []
        rank = {name: i for i, name in enumerate(order)}

        def key(name: str, rank: dict[str, int] = rank) -> tuple[int, int, str]:
            base = name.split("(", 1)[0]
            return (rank.get(base, len(rank)), _index_sort(name), name)

        entries: list[tuple[str, str]] = []
        for name in sorted(values, key=key):
            var = schema.find(name.split("(", 1)[0], namelist)
            entries.append((name, format_value(values[name], var.type if var else None)))
        for var_name, by_kind in calc.per_kind.items():
            var = schema.find(var_name, namelist)
            if var is None or var.namelist != namelist.upper():
                continue
            for kind, value in by_kind.items():
                if kind in species:
                    index = species.index(kind) + 1
                    entries.append((f"{var.name.lower()}({index})", format_value(value, var.type)))
        entries.sort(key=lambda e: key(e[0]))
        lines.append(f"&{namelist.upper()}")
        lines.extend(f"  {name} = {text}" for name, text in entries)
        lines.append("/")
    return lines


def _index_sort(name: str) -> int:
    if "(" not in name:
        return -1
    inside = name.split("(", 1)[1].rstrip(")")
    try:
        return int(inside.split(",")[0])
    except ValueError:
        return 0


def _fmt(x: float) -> str:
    return POSITION_FORMAT.format(x + 0.0)  # + 0.0 turns -0.0 into 0.0


def _write(calc: PwCalculation) -> str:
    schema = calc.schema
    s = calc.structure
    lines = _namelist_lines(calc, schema)

    lines.append("ATOMIC_SPECIES")
    table = s.kind_table()
    for kind in calc.species:
        mass = float(atomic_masses[s.numbers[s.kinds.index(kind)]])
        info = calc.pseudos.get(kind)
        name = info.filename if info is not None else f"<no pseudopotential for {table[kind]}>"
        lines.append(f"  {kind:<3} {mass:12.6f}  {name}")

    lines.append("ATOMIC_POSITIONS crystal")
    assert s.fixed is not None
    any_fixed = bool(s.fixed.any())
    for kind, frac, fixed in zip(s.kinds, s.scaled_positions, s.fixed, strict=True):
        row = f"  {kind:<3} {_fmt(frac[0])} {_fmt(frac[1])} {_fmt(frac[2])}"
        if any_fixed:
            row += "  " + " ".join("0" if f else "1" for f in fixed)
        lines.append(row)

    lines.extend(_kpoint_lines(calc.kpoints))

    lines.append("CELL_PARAMETERS angstrom")
    for vector in s.cell:
        lines.append(f"  {_fmt(vector[0])} {_fmt(vector[1])} {_fmt(vector[2])}")

    if calc.hubbard is not None and calc.hubbard.u:
        lines.append(f"HUBBARD {{{calc.hubbard.projector}}}")
        for (kind, manifold), u in sorted(calc.hubbard.u.items()):
            lines.append(f"  U {kind}-{manifold} {format_value(float(u), 'REAL')}")
    return "\n".join(lines) + "\n"


def _kpoint_lines(kpoints: KPoints) -> list[str]:
    if isinstance(kpoints, KGamma):
        return ["K_POINTS gamma"]
    if isinstance(kpoints, KMesh):
        m, sh = kpoints.mesh, kpoints.shift
        return ["K_POINTS automatic", f"  {m[0]} {m[1]} {m[2]} {sh[0]} {sh[1]} {sh[2]}"]
    if isinstance(kpoints, KList):
        lines = [f"K_POINTS {kpoints.units}", f"  {len(kpoints.kpts)}"]
        for k, w in zip(kpoints.kpts, kpoints.weights, strict=True):
            lines.append(f"  {_fmt(k[0])} {_fmt(k[1])} {_fmt(k[2])} {float(w):.10g}")
        return lines
    raise TypeError(f"unknown k-points specification {kpoints!r}")


__all__ = [
    "HubbardSpec",
    "PwCalculation",
    "pseudos_by_kind",
    "starting_magnetization",
]
