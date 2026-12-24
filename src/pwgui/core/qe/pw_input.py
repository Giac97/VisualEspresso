# SPDX-License-Identifier: GPL-3.0-or-later
"""pw.x input model and deterministic writer.

A :class:`PwCalculation` is structure + pseudopotentials (by kind) + k-points + namelist
parameters. The writer computes the managed variables (``ibrav=0``, ``nat``, ``ntyp``,
``pseudo_dir``), writes the cell as ``CELL_PARAMETERS angstrom`` and positions in ``crystal``
coordinates with 10 decimals, and maps per-kind values to 1-based species indices. The same inputs
always give byte-identical text.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ase.data import atomic_masses

from pwgui.core.qe.fortran import format_value
from pwgui.core.qe.kpoints import KGamma, KList, KMesh, KPoints
from pwgui.core.qe.pseudos import (
    PseudoInfo,
    PseudoLibrary,
    common_directory,
    file_md5,
)
from pwgui.core.qe.pw_rules import namelists_read
from pwgui.core.qe.schema.model import ProgramSchema
from pwgui.core.qe.schema.registry import load_schema
from pwgui.core.qe.validate import Issue, has_errors
from pwgui.core.structure.model import Structure
from pwgui.errors import PseudoError, PwguiError, StructureError, ValidationError

NAMELIST_ORDER = ("control", "system", "electrons", "ions", "cell", "fcp", "rism")
DEFAULT_PREFIX = "pwgui"
DEFAULT_OUTDIR = "./out"
#: version of :meth:`PwCalculation.to_dict` output
CALCULATION_FORMAT = 1
POSITION_FORMAT = "{:16.10f}"


@dataclass(frozen=True)
class HubbardSpec:
    """HUBBARD card (QE ≥ 7.1 syntax). ``u`` maps (kind, manifold) → U in eV, e.g. ("Fe1", "3d")."""

    projector: str = "ortho-atomic"
    u: Mapping[tuple[str, str], float] = field(default_factory=dict)


@dataclass(frozen=True)
class PwCalculation:
    """A complete pw.x calculation: structure, pseudopotentials by kind, k-points and parameters.

    Immutable. :meth:`to_text` writes ``pw.in`` deterministically (managed keys such as ``nat`` and
    ``pseudo_dir`` are computed), :meth:`validate` lists the issues, and :meth:`to_dict` /
    :meth:`from_dict` serialize it for decks and projects."""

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

    # ------------------------------------------------------------------ serialization
    def to_dict(self, md5: Callable[[PseudoInfo], str] | None = None) -> dict[str, Any]:
        """JSON-compatible description (WP8 ``pwgui.json``, WP9 project store).

        The structure is referenced by its content id (store it separately); pseudopotentials by
        file name and md5. ``md5`` defaults to hashing the file (pass ``library.md5`` to cache).
        """
        digest = md5 or (lambda info: info.md5 or file_md5(info.path))
        return {
            "format": CALCULATION_FORMAT,
            "program": "pw.x",
            "qe_version": self.qe_version,
            "structure_id": self.structure.id,
            "pseudos": {
                kind: {"filename": info.filename, "element": info.element, "md5": digest(info)}
                for kind, info in self.pseudos.items()
            },
            "kpoints": _kpoints_to_dict(self.kpoints),
            "parameters": self.params(),
            "per_kind": {k: dict(v) for k, v in self.per_kind.items()},
            "hubbard": None
            if self.hubbard is None
            else {
                "projector": self.hubbard.projector,
                "u": [[k, m, float(u)] for (k, m), u in sorted(self.hubbard.u.items())],
            },
            "pseudo_dir": None if self.pseudo_dir is None else str(self.pseudo_dir),
        }

    def settings_dict(self) -> dict[str, Any]:
        """The part of :meth:`to_dict` that is neither structure nor pseudopotentials."""
        data = self.to_dict(md5=lambda info: "")
        return {key: data[key] for key in ("kpoints", "parameters", "per_kind", "hubbard")}

    def with_settings(self, data: Mapping[str, Any]) -> PwCalculation:
        """This structure and these pseudopotentials with the settings of a
        :meth:`settings_dict`."""
        return dataclasses.replace(
            self,
            kpoints=_kpoints_from_dict(data["kpoints"]),
            parameters={nl: dict(values) for nl, values in data["parameters"].items()},
            per_kind={k: dict(v) for k, v in data.get("per_kind", {}).items()},
            hubbard=_hubbard_from_dict(data.get("hubbard")),
        )

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        structure: Structure,
        library: PseudoLibrary | Mapping[str, PseudoInfo],
    ) -> PwCalculation:
        """Inverse of :meth:`to_dict`. Pseudopotentials are found in ``library`` by file name
        (or, failing that, by md5), or taken by kind from a mapping (a workflow's supervisor has
        no library). A file whose md5 differs from the recorded one is an error."""
        if data.get("format") != CALCULATION_FORMAT or data.get("program") != "pw.x":
            raise PwguiError(
                f"Unsupported calculation data (format {data.get('format')!r}, program "
                f"{data.get('program')!r}); it was written by another PWGui version."
            )
        if data["structure_id"] != structure.id:
            raise StructureError(
                f"The calculation belongs to structure {data['structure_id'][:12]}, not "
                f"{structure.id[:12]} ({structure.formula})."
            )
        pseudos = {
            kind: _resolve_pseudo(library, ref["filename"], ref["md5"], kind)
            for kind, ref in data["pseudos"].items()
        }
        pseudo_dir = data.get("pseudo_dir")
        return cls(
            structure=structure,
            pseudos=pseudos,
            kpoints=_kpoints_from_dict(data["kpoints"]),
            parameters={nl: dict(values) for nl, values in data["parameters"].items()},
            per_kind={k: dict(v) for k, v in data.get("per_kind", {}).items()},
            hubbard=_hubbard_from_dict(data.get("hubbard")),
            pseudo_dir=None if pseudo_dir is None else Path(pseudo_dir),
            qe_version=data.get("qe_version"),
        )

    # ------------------------------------------------------------------ construction
    @classmethod
    def default_scf(
        cls,
        structure: Structure,
        pseudos: Mapping[str, PseudoInfo],
        kspacing: float = 0.2,
        qe_version: str | None = None,
    ) -> PwCalculation:
        """A Normal-precision SCF: ``build_pw(structure, pseudos, CalcOptions(kspacing=…))``.

        Cutoffs from the pseudos, MV smearing, forces and stress, spin if the structure has
        moments. ``pseudos`` may be keyed by kind or by element.
        """
        from pwgui.core.qe.options import CalcOptions, build_pw

        return build_pw(structure, pseudos, CalcOptions(kspacing=kspacing), qe_version=qe_version)


def input_rows(data: Mapping[str, Any]) -> list[tuple[str, str]]:
    """A compact read-only view of a stored calculation (:meth:`PwCalculation.to_dict`):
    ``(name, value)`` rows for the parameters (``namelist.variable``), per-kind values,
    k-points and pseudopotentials. For results views and ``pwgui project show``."""
    rows: list[tuple[str, str]] = []
    step = data.get("step")
    if isinstance(step, Mapping):  # a workflow step: rendered when it runs
        rows.append(("Step", f"{step.get('name')} ({step.get('kind')})"))
        if step.get("parent"):
            rows.append(("Reads from", str(step["parent"])))
        for name, value in (step.get("options") or {}).items():
            if name == "calculation":  # its settings are listed below
                continue
            rows.append((str(name), repr(value) if isinstance(value, str) else str(value)))
    for namelist, values in (data.get("parameters") or {}).items():
        for name, value in values.items():
            text = repr(value) if isinstance(value, str) else str(value)
            rows.append((f"{namelist}.{name}", text))
    for name, by_kind in (data.get("per_kind") or {}).items():
        for kind, value in by_kind.items():
            rows.append((f"{name}({kind})", str(value)))
    hubbard = data.get("hubbard")
    if hubbard:
        for kind, manifold, u in hubbard.get("u", []):
            rows.append((f"Hubbard U {kind}-{manifold}", f"{u} eV ({hubbard.get('projector')})"))
    k = data.get("kpoints") or {}
    if k.get("type") == "automatic":
        mesh = " × ".join(str(n) for n in k["mesh"])
        shift = " ".join(str(n) for n in k.get("shift", [0, 0, 0]))
        rows.append(("K-points", f"{mesh} (shift {shift})"))
    elif k.get("type") == "gamma":
        rows.append(("K-points", "Γ only"))
    elif k.get("type") == "list":
        rows.append(("K-points", f"{len(k.get('kpts', []))} listed ({k.get('units')})"))
    for kind, pseudo in (data.get("pseudos") or {}).items():
        rows.append((f"Pseudopotential {kind}", str(pseudo.get("filename"))))
    return rows


def _hubbard_from_dict(data: Mapping[str, Any] | None) -> HubbardSpec | None:
    if data is None:
        return None
    return HubbardSpec(data["projector"], {(k, m): float(u) for k, m, u in data["u"]})


def _kpoints_to_dict(kpoints: KPoints) -> dict[str, Any]:
    if isinstance(kpoints, KGamma):
        return {"type": "gamma"}
    if isinstance(kpoints, KMesh):
        return {"type": "automatic", "mesh": list(kpoints.mesh), "shift": list(kpoints.shift)}
    data: dict[str, Any] = {
        "type": "list",
        "units": kpoints.units,
        "kpts": np.asarray(kpoints.kpts, float).tolist(),
        "weights": np.asarray(kpoints.weights, float).tolist(),
    }
    if kpoints.path:
        data["path"] = True
    return data


def _kpoints_from_dict(data: Mapping[str, Any]) -> KPoints:
    kind = data.get("type")
    if kind == "gamma":
        return KGamma()
    if kind == "automatic":
        m, sh = data["mesh"], data.get("shift", [0, 0, 0])
        return KMesh((int(m[0]), int(m[1]), int(m[2])), (int(sh[0]), int(sh[1]), int(sh[2])))
    if kind == "list":
        return KList(
            np.array(data["kpts"], float),
            np.array(data["weights"], float),
            data.get("units", "crystal"),
            path=bool(data.get("path", False)),
        )
    raise PwguiError(f"Unknown k-points type {kind!r}.")


def _resolve_pseudo(
    library: PseudoLibrary | Mapping[str, PseudoInfo], filename: str, md5: str, kind: str
) -> PseudoInfo:
    if isinstance(library, Mapping):
        given = library.get(kind)
        if given is None:
            raise PseudoError(f"No pseudopotential given for kind {kind} ({filename}).")
        actual = file_md5(given.path)
        if actual != md5:
            raise PseudoError(
                f"{given.path} differs from the file this calculation used (md5 {actual}, "
                f"expected {md5}). Restore the original file; results with another file are "
                "not comparable."
            )
        return given
    try:
        info = library.get(filename)
    except PseudoError:
        try:
            return library.get(md5)  # same content under another name
        except PseudoError:
            dirs = ", ".join(str(d) for d in library.dirs) or "(none)"
            raise PseudoError(
                f"Pseudopotential {filename} (kind {kind}, md5 {md5}) is not in the library "
                f"({dirs}). Copy it there or add its directory in Preferences."
            ) from None
    actual = library.md5(info)
    if actual != md5:
        raise PseudoError(
            f"{info.path} differs from the file this calculation used (md5 {actual}, expected "
            f"{md5}). Restore the original file; results with another file are not comparable."
        )
    return info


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
        option = f"{kpoints.units}_b" if kpoints.path else kpoints.units
        lines = [f"K_POINTS {option}", f"  {len(kpoints.kpts)}"]
        for k, w in zip(kpoints.kpts, kpoints.weights, strict=True):
            weight = str(round(float(w))) if kpoints.path else f"{float(w):.10g}"
            lines.append(f"  {_fmt(k[0])} {_fmt(k[1])} {_fmt(k[2])} {weight}")
        return lines
    raise TypeError(f"unknown k-points specification {kpoints!r}")


__all__ = [
    "HubbardSpec",
    "PwCalculation",
    "input_rows",
    "pseudos_by_kind",
    "starting_magnetization",
]
