# SPDX-License-Identifier: GPL-3.0-or-later
"""Validation of a :class:`~pwgui.core.qe.pw_input.PwCalculation`.

Two groups of checks: **schema** (names, types, options, array indices, managed keys; from the
QE ``.def`` files) and **physics** (pseudopotentials, cutoffs, geometry, magnetism, k-points).
Every issue has a stable ``code``; the message names the variable, kind or site and suggests a
fix.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from pwgui.core.qe.families import recommended_cutoffs
from pwgui.core.qe.kpoints import KMesh
from pwgui.core.qe.pseudos import (
    DUAL_NC,
    DUAL_USPAW,
    PseudoInfo,
    common_directory,
    normalize_functional,
)
from pwgui.core.qe.pw_rules import CELL_CALCULATIONS, hybrid_parent, is_managed, namelists_read
from pwgui.core.qe.schema.model import OPEN_OPTION_VARIABLES, ProgramSchema, Variable
from pwgui.core.qe.validate import Issue
from pwgui.core.structure.edit import MAGNETIC_ELEMENTS
from pwgui.core.structure.model import MAX_NUMBERED_KINDS, moment_groups

if TYPE_CHECKING:
    from pwgui.core.qe.pw_input import PwCalculation
    from pwgui.core.qe.schema.registry import Program

#: interatomic distances (Å) below this are an error: almost certainly duplicated atoms
MIN_DISTANCE = 0.5
#: fraction of the covalent-radius sum below which a contact is suspicious
CLOSE_CONTACT_FACTOR = 0.7
#: ecutrho below 4·ecutwfc is rejected by pw.x; this tolerance absorbs float noise
_EPS = 1e-6

_NAME = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^)]*)\))?\s*$")


def validate_pw(calc: PwCalculation) -> list[Issue]:
    """All pw.x checks for a calculation: schema, per-kind values, pseudopotentials, cutoffs,
    geometry, magnetism, smearing and k-points. Tests rely on the ``code`` of each Issue."""
    schema = calc.schema
    issues: list[Issue] = []
    issues += _schema_checks(calc, schema)
    issues += _per_kind_checks(calc, schema)
    issues += _pseudo_checks(calc)
    issues += _cutoff_checks(calc)
    issues += _geometry_checks(calc)
    issues += _kind_checks(calc)
    issues += _constraint_checks(calc)
    issues += _dynamics_checks(calc)
    issues += _magnetism_checks(calc)
    issues += _occupation_checks(calc)
    issues += _kpoint_checks(calc)
    issues += _hubbard_checks(calc)
    issues += _dipole_checks(calc)
    return issues


# ====================================================================== schema
def _schema_checks(calc: PwCalculation, schema: ProgramSchema) -> Iterator[Issue]:
    params = calc.params()
    read = {n.lower() for n in namelists_read(params)}
    sizes = {"ntyp": len(calc.species), "nat": calc.structure.nat}
    for namelist, values in params.items():
        nl = schema.namelist(namelist)
        if nl is None:
            known = ", ".join(f"&{n.name}" for n in schema.namelists)
            yield Issue(
                "error",
                "schema.unknown_namelist",
                f"&{namelist.upper()} is not a pw.x namelist (QE {schema.qe_version}): use one "
                f"of {known}.",
                namelist,
            )
            continue
        if values and namelist not in read:
            calculation = params.get("control", {}).get("calculation", "scf")
            yield Issue(
                "warning",
                "schema.namelist_not_read",
                f"pw.x does not read &{nl.name} for calculation='{calculation}', so its "
                f"{len(values)} setting(s) are not written.",
                namelist,
            )
        for name, value in values.items():
            yield from check_variable(schema, namelist, name, value, sizes)


def _pw_managed(base: str) -> str | None:
    if not is_managed(base):
        return None
    return (
        f"{base} is computed by PWGui (cells are written with ibrav=0 and CELL_PARAMETERS; "
        "pseudo_dir is the pseudopotentials' directory). Remove it from the parameters."
    )


def check_variable(
    schema: ProgramSchema,
    namelist: str,
    name: str,
    value: Any,
    sizes: Mapping[str, int],
    *,
    program: Program = "pw",
    managed: Callable[[str], str | None] = _pw_managed,
) -> Iterator[Issue]:
    """Schema checks of one namelist entry: name, managed key, array indices, type and options.

    ``managed(base)`` returns why a variable is computed by PWGui, or None when users may set it.
    ``sizes`` gives the array bounds named in the schema (``ntyp``, ``nfile``, …)."""
    where = f"{namelist}.{name}"
    match = _NAME.match(name)
    if match is None:
        yield Issue("error", "schema.bad_name", f"{name!r} is not a valid variable name.", where)
        return
    base, index_text = match.group(1), match.group(2)
    reason = managed(base)
    if reason is not None:
        yield Issue("error", "schema.managed", reason, where)
        return
    var = schema.find(base, namelist)
    if var is None:
        elsewhere = schema.find(base)
        if elsewhere is not None and elsewhere.namelist:
            hint = f" It belongs to &{elsewhere.namelist}."
        else:
            from pwgui.core.qe.schema.registry import suggest

            close = suggest(program, base, qe_version=schema.qe_version)
            hint = f" Did you mean {', '.join(close)}?" if close else ""
        yield Issue(
            "error",
            "schema.unknown_var",
            f"{base} is not a variable of &{namelist.upper()} (QE {schema.qe_version}).{hint}",
            where,
        )
        return
    yield from _check_indices(var, index_text, sizes, where)
    yield from _check_type(var, value, where)


def _check_indices(
    var: Variable, index_text: str | None, sizes: Mapping[str, int], where: str
) -> Iterator[Issue]:
    if var.kind == "scalar":
        if index_text is not None:
            yield Issue(
                "error", "schema.not_array", f"{var.name} is not an array; drop the index.", where
            )
        return
    if index_text is None:
        dims = len(var.end) or 1
        example = ",".join(["1"] * dims)
        yield Issue(
            "error",
            "schema.missing_index",
            f"{var.name} is an array: give an index, e.g. {var.name}({example}). Per-kind "
            "values are set by kind label (per_kind) instead.",
            where,
        )
        return
    parts = [p.strip() for p in index_text.split(",")]
    if len(var.end) and len(parts) != len(var.end):
        yield Issue(
            "error",
            "schema.index",
            f"{var.name} takes {len(var.end)} indices, got {len(parts)}.",
            where,
        )
        return
    for i, part in enumerate(parts):
        try:
            index = int(part)
        except ValueError:
            yield Issue(
                "error", "schema.index", f"{var.name}: index {part!r} is not an integer.", where
            )
            continue
        lo = _bound(var.start[i] if i < len(var.start) else "1", sizes)
        hi = _bound(var.end[i] if i < len(var.end) else "", sizes)
        if (lo is not None and index < lo) or (hi is not None and index > hi):
            span = f"{var.start[i] if i < len(var.start) else 1}..{var.end[i]}"
            values = f" = {lo}..{hi}" if lo is not None and hi is not None else ""
            yield Issue(
                "error",
                "schema.index",
                f"{var.name}({index_text}): index {index} is outside {span}{values}.",
                where,
            )


def _bound(text: str, sizes: Mapping[str, int]) -> int | None:
    text = text.strip().lower()
    if text.isdigit():
        return int(text)
    return sizes.get(text)


def _type_ok(type_: str, value: Any) -> bool:
    t = type_.upper()
    if t == "LOGICAL":
        return isinstance(value, bool)
    if t == "INTEGER":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "REAL":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if t == "CHARACTER":
        return isinstance(value, str)
    return True


def _check_type(var: Variable, value: Any, where: str) -> Iterator[Issue]:
    if not _type_ok(var.type, value):
        yield Issue(
            "error",
            "schema.type",
            f"{var.name} is {var.type}, got {type(value).__name__} {value!r}.",
            where,
        )
        return
    if (
        var.type.upper() == "CHARACTER"
        and var.options
        and var.name.lower() not in OPEN_OPTION_VARIABLES
        and var.canonical(value) is None
    ):
        allowed = ", ".join(f"'{o.values[0]}'" for o in var.options)
        yield Issue(
            "error",
            "schema.option",
            f"{var.name} = '{value}' is not allowed: use one of {allowed}.",
            where,
        )


def _per_kind_checks(calc: PwCalculation, schema: ProgramSchema) -> Iterator[Issue]:
    species = set(calc.species)
    params = calc.params()
    for name, by_kind in calc.per_kind.items():
        var = schema.find(name)
        if var is None or var.kind != "array" or [e.lower() for e in var.end] != ["ntyp"]:
            yield Issue(
                "error",
                "schema.per_kind_var",
                f"{name} is not a per-species array of pw.x (indexed 1..ntyp).",
                f"per_kind.{name}",
            )
            continue
        namelist = (var.namelist or "").lower()
        if any(k.split("(", 1)[0] == var.name.lower() for k in params.get(namelist, {})):
            yield Issue(
                "error",
                "schema.per_kind_duplicate",
                f"{var.name} is set both by kind (per_kind) and by index in &{var.namelist}; "
                "keep one.",
                f"{namelist}.{var.name.lower()}",
            )
        for kind, value in by_kind.items():
            if kind not in species:
                yield Issue(
                    "error",
                    "kind.unknown",
                    f"{var.name} is set for kind {kind!r}, which is not in the structure "
                    f"(kinds: {', '.join(calc.species)}).",
                    f"kind:{kind}",
                )
            yield from _check_type(var, value, f"{namelist}.{var.name.lower()}")


# ====================================================================== pseudopotentials
def _pseudo_checks(calc: PwCalculation) -> Iterator[Issue]:
    table = calc.structure.kind_table()
    present = []
    for kind in calc.species:
        info = calc.pseudos.get(kind)
        if info is None:
            yield Issue(
                "error",
                "pseudo.missing",
                f"No pseudopotential for kind {kind} ({table[kind]}): add a UPF file for "
                f"{table[kind]} to a pseudopotential directory (Preferences) and select it.",
                f"kind:{kind}",
            )
            continue
        present.append(info)
        if info.element != table[kind]:
            yield Issue(
                "error",
                "pseudo.element_mismatch",
                f"{info.filename} is a {info.element} pseudopotential, but kind {kind} is "
                f"{table[kind]}.",
                f"kind:{kind}",
            )
    if not present:
        return
    functionals = {p.functional or p.functional_raw for p in present}
    if len(functionals) > 1:
        yield Issue(
            "warning",
            "pseudo.mixed_functional",
            "The pseudopotentials were generated with different functionals "
            f"({', '.join(sorted(functionals))}); pw.x will stop unless input_dft is set. Use "
            "files of one functional.",
            "pseudos",
        )
    input_dft = calc.get("system", "input_dft")
    if isinstance(input_dft, str) and input_dft.strip():
        yield from _input_dft_checks(input_dft, present)
    if calc.get("system", "lspinorb") is True:
        scalar = sorted(p.filename for p in present if p.relativistic != "full")
        if scalar:
            yield Issue(
                "error",
                "pseudo.spinorbit_needs_full",
                f"lspinorb needs fully relativistic pseudopotentials; not: {', '.join(scalar)}.",
                "system.lspinorb",
            )
    if calc.pseudo_dir is None and common_directory(present) is None:
        dirs = sorted({str(p.path.parent) for p in present})
        yield Issue(
            "error",
            "pseudo.several_dirs",
            f"pw.x reads pseudopotentials from one directory, but these are in {', '.join(dirs)}. "
            "Put them in one directory (or set pseudo_dir explicitly).",
            "pseudos",
        )


def _input_dft_checks(input_dft: str, present: list[PseudoInfo]) -> Iterator[Issue]:
    parent = hybrid_parent(input_dft)
    wanted = parent or normalize_functional(input_dft) or input_dft.strip()
    differing = sorted(p.filename for p in present if (p.functional or "") != wanted)
    if differing and parent is not None:
        yield Issue(
            "warning",
            "pseudo.functional_vs_input_dft",
            f"{input_dft} is a hybrid built on {parent}, but {', '.join(differing)} "
            f"{'was' if len(differing) == 1 else 'were'} generated with another functional. "
            f"Use {parent} pseudopotentials with {input_dft}.",
            "system.input_dft",
        )
    elif differing:
        yield Issue(
            "warning",
            "pseudo.functional_vs_input_dft",
            f"input_dft='{input_dft}' overrides the functional of {', '.join(differing)}. "
            "This is rarely consistent; prefer pseudopotentials made with that functional.",
            "system.input_dft",
        )
    elif parent is not None:
        yield Issue(
            "info",
            "pseudo.hybrid_on_parent",
            f"{input_dft} uses the {parent} pseudopotentials. This is standard practice: "
            "hybrid-consistent pseudopotentials are rare, and QE's ld1.x cannot generate them.",
            "system.input_dft",
        )
    if parent is not None:
        soft = sorted(p.filename for p in present if p.is_ultrasoft_or_paw)
        if soft:
            yield Issue(
                "warning",
                "pseudo.hybrid_uspp",
                f"Hybrid functionals with ultrasoft/PAW files ({', '.join(soft)}) are slower "
                "and less complete in pw.x (no ecutfock, limited forces and stress). Prefer "
                "norm-conserving pseudopotentials, e.g. PseudoDojo or SG15.",
                "pseudos",
            )


def _ecutfock_checks(calc: PwCalculation) -> Iterator[Issue]:
    """QE 7.5 INPUT_PW: ecutfock is "not implemented for stress calculation and for US-PP and
    PAW pseudopotentials"."""
    if calc.get("system", "ecutfock") is None:
        return
    reasons = []
    calculation = str(calc.get("control", "calculation") or "scf").lower()
    if calculation in CELL_CALCULATIONS:
        reasons.append(f"calculation='{calculation}' needs the stress")
    elif calc.get("control", "tstress") is True:
        reasons.append("tstress is on")
    soft = sorted(p.filename for p in calc.pseudos.values() if p.is_ultrasoft_or_paw)
    if soft:
        reasons.append(f"{', '.join(soft)} {'is' if len(soft) == 1 else 'are'} ultrasoft/PAW")
    if reasons:
        yield Issue(
            "error",
            "cutoff.ecutfock_unsupported",
            f"pw.x doesn't implement ecutfock here: {'; '.join(reasons)}. Remove ecutfock "
            "(it defaults to ecutrho), or turn off stress and use norm-conserving files.",
            "system.ecutfock",
        )


def _cutoff_checks(calc: PwCalculation) -> Iterator[Issue]:
    yield from _ecutfock_checks(calc)
    ecutwfc = calc.get("system", "ecutwfc")
    if not isinstance(ecutwfc, int | float) or isinstance(ecutwfc, bool):
        yield Issue(
            "error",
            "cutoff.ecutwfc_missing",
            "ecutwfc (wavefunction cutoff, Ry) is required.",
            "system.ecutwfc",
        )
        return
    ecutrho = calc.get("system", "ecutrho")
    if not isinstance(ecutrho, int | float) or isinstance(ecutrho, bool):
        ecutrho = 4 * ecutwfc  # pw.x default
    if ecutrho < 4 * ecutwfc - _EPS:
        yield Issue(
            "error",
            "cutoff.ecutrho_too_small",
            f"ecutrho ({ecutrho:g} Ry) must be at least 4 × ecutwfc ({4 * ecutwfc:g} Ry).",
            "system.ecutrho",
        )
    for kind in calc.species:
        info = calc.pseudos.get(kind)
        if info is None:
            continue
        source = f"{info.filename} suggests"
        tested = recommended_cutoffs(info)  # the lowest: below it is "below the suggestion"
        if tested is not None:  # a family's tested values replace the header's hints
            spec, entry = tested
            info = dataclasses.replace(
                info, wfc_cutoff_ry=entry.ecutwfc_ry, rho_cutoff_ry=entry.ecutrho_ry
            )
            source = f"{spec.label} recommends for {info.filename}"
        if info.wfc_cutoff_ry is None:
            yield Issue(
                "warning",
                "pseudo.cutoff_unknown",
                f"{info.filename} suggests no cutoffs; check its documentation or run a cutoff "
                "convergence test.",
                f"kind:{kind}",
            )
            continue
        dual = DUAL_USPAW if info.is_ultrasoft_or_paw else DUAL_NC
        rho_min = info.rho_cutoff_ry or dual * info.wfc_cutoff_ry
        if ecutwfc < info.wfc_cutoff_ry - 0.5 or ecutrho < rho_min - 0.5:
            yield Issue(
                "warning",
                "cutoff.below_suggestion",
                f"{source} at least {info.wfc_cutoff_ry:.0f} / {rho_min:.0f} Ry "
                f"(ecutwfc / ecutrho); the input has {ecutwfc:g} / {ecutrho:g} Ry.",
                "system.ecutwfc" if ecutwfc < info.wfc_cutoff_ry - 0.5 else "system.ecutrho",
            )


# ====================================================================== structure
def _geometry_checks(calc: PwCalculation) -> Iterator[Issue]:
    from ase.data import covalent_radii
    from ase.neighborlist import neighbor_list

    s = calc.structure
    if s.nat < 2 and not any(s.pbc):
        return
    radii = covalent_radii[np.asarray(s.numbers)]
    cutoff = max(MIN_DISTANCE, CLOSE_CONTACT_FACTOR * 2 * float(radii.max())) + 1e-6
    i_idx, j_idx, dist = neighbor_list("ijd", s.to_ase(), cutoff)
    reported: set[tuple[int, int]] = set()
    for i, j, d in sorted(
        zip(i_idx.tolist(), j_idx.tolist(), dist.tolist(), strict=True), key=lambda t: t[2]
    ):
        pair = (min(i, j), max(i, j))
        if pair in reported or i > j:
            continue
        symbols = s.symbols
        if i == j:
            what = f"Atom {i + 1} ({symbols[i]}) is {d:.2f} Å from its own periodic image"
        else:
            what = f"Atoms {i + 1} ({symbols[i]}) and {j + 1} ({symbols[j]}) are {d:.2f} Å apart"
        if d < MIN_DISTANCE:
            reported.add(pair)
            yield Issue(
                "error",
                "geometry.overlap",
                f"{what}: overlapping atoms (duplicate?). Remove one or fix the cell.",
                f"site:{i}",
            )
        elif d < CLOSE_CONTACT_FACTOR * (radii[i] + radii[j]):
            reported.add(pair)
            yield Issue(
                "warning",
                "geometry.close_contact",
                f"{what}, much closer than a typical bond "
                f"({radii[i] + radii[j]:.2f} Å). Check the structure.",
                f"site:{i}",
            )
        if len(reported) >= 10:
            return


def _dipole_checks(calc: PwCalculation) -> Iterator[Issue]:
    """A sawtooth (``tefield``) needs ``edir``; a dipole correction (``dipfield``) also needs a
    slab, the drop along its normal and in its vacuum, and ``eamp = 0`` (or it adds a field)."""
    from pwgui.core.qe import dipole

    tefield = calc.get("control", "tefield") is True
    dipfield = calc.get("control", "dipfield") is True
    if dipfield and not tefield:
        yield Issue(
            "warning",
            "dipole.ignored",
            "dipfield is set but tefield is not: pw.x adds no dipole correction. Set tefield "
            "too (the Dipole correction option does both).",
            "control.dipfield",
        )
    if not tefield:
        return
    s = calc.structure
    axis = dipole.slab_axis(s)
    if dipfield and axis is None:
        yield Issue(
            "error",
            "dipole.not_slab",
            "A dipole correction needs a slab: vacuum (at least "
            f"{dipole.MIN_SLAB_VACUUM:g} Å) along one cell vector only. Turn it off, or add "
            "vacuum along the surface normal.",
            "control.dipfield",
        )
        return
    edir = calc.get("system", "edir")
    if not isinstance(edir, int) or edir not in (1, 2, 3):
        yield Issue(
            "error",
            "dipole.edir",
            "tefield needs edir, the cell vector (1, 2 or 3) along which the sawtooth "
            "potential varies: the slab normal.",
            "system.edir",
        )
        return
    if not dipfield or axis is None:
        return
    if edir != axis + 1:
        yield Issue(
            "error",
            "dipole.axis",
            f"edir = {edir}, but the slab's vacuum is along cell vector {axis + 1}: the "
            f"correction must act along the surface normal. Set edir = {axis + 1}.",
            "system.edir",
        )
        return
    saw = dipole.sawtooth_from(calc.params())
    assert saw is not None
    distance = dipole.drop_distance(s, saw)
    region = f"[{saw.emaxpos:g}, {saw.emaxpos + saw.eopreg:g}]"
    suggestion = dipole.sawtooth(s)
    hint = (
        f" Use emaxpos = {suggestion.emaxpos:g} and eopreg = {suggestion.eopreg:g} (the middle "
        "of the vacuum)."
        if suggestion is not None
        else ""
    )
    if distance == 0.0:
        yield Issue(
            "error",
            "dipole.in_atoms",
            f"The sawtooth's drop ({region} of cell vector {edir}) contains atoms: pw.x then "
            f"gives unphysical forces. Put it in the vacuum.{hint}",
            "system.emaxpos",
        )
    elif distance < dipole.MARGIN:
        yield Issue(
            "warning",
            "dipole.near_atoms",
            f"The sawtooth's drop ({region} of cell vector {edir}) is {distance:.2f} Å from an "
            f"atom; keep it at least {dipole.MARGIN:g} Å away, where the density is "
            f"negligible.{hint}",
            "system.emaxpos",
        )
    if saw.eamp != 0.0:
        unset = calc.get("system", "eamp") is None
        default = " (pw.x's default when eamp is not set)" if unset else ""
        yield Issue(
            "warning",
            "dipole.field",
            f"eamp = {saw.eamp:g} Ha a.u.{default} adds an external electric field to the "
            "dipole correction. Set eamp = 0 for the correction alone.",
            "system.eamp",
        )


#: pw.x's limit on species (``nsx = ntypx = 10`` in Modules/parameters.f90)
MAX_SPECIES = 10


def _kind_checks(calc: PwCalculation) -> Iterator[Issue]:
    s = calc.structure
    if len(s.species) > MAX_SPECIES:
        yield Issue(
            "error",
            "kind.too_many",
            f"The structure has {len(s.species)} species labels ({', '.join(s.species)}), but "
            f'pw.x accepts at most {MAX_SPECIES} ("ntyp too large, increase NSX"). Merge '
            "kinds that need not differ (same element, moment and U).",
            "system.ntyp",
        )


def _constraint_checks(calc: PwCalculation) -> Iterator[Issue]:
    calculation = str(calc.get("control", "calculation") or "scf").lower()
    fixed = calc.structure.fixed
    if calculation in ("relax", "md") and fixed is not None and bool(fixed.all()):
        yield Issue(
            "error",
            "relax.all_fixed",
            f"Every atom is fixed in all directions, so calculation='{calculation}' has nothing "
            "to move. Free some atoms, or run an SCF (vc-relax would still relax the cell).",
            "control.calculation",
        )


#: thermostats of fixed-cell MD that pw.x's vc-md (vcsmd) ignores without a word
_MD_ONLY_THERMOSTATS = frozenset({"svr", "berendsen", "andersen"})
#: a thermostat faster than this many steps replaces the dynamics
MIN_COUPLING_STEPS = 10


def _dynamics_checks(calc: PwCalculation) -> Iterator[Issue]:
    calculation = str(calc.get("control", "calculation") or "scf").lower()
    if calculation not in ("md", "vc-md"):
        return
    thermostat = str(calc.get("ions", "ion_temperature") or "not_controlled").lower()
    if calculation == "vc-md":
        if thermostat in _MD_ONLY_THERMOSTATS:
            yield Issue(
                "error",
                "md.thermostat_ignored",
                f"pw.x ignores the {thermostat} thermostat when the cell moves: the temperature "
                "would run free. Use velocity rescaling, or a fixed cell.",
                "ions.ion_temperature",
            )
        if str(calc.get("cell", "cell_dynamics") or "none").lower() == "none":
            yield Issue(
                "warning",
                "md.cell_fixed",
                "cell_dynamics = 'none' keeps the cell fixed in a vc-md run. Use 'w' "
                "(Wentzcovitch) or 'pr' (Parrinello-Rahman).",
                "cell.cell_dynamics",
            )
    elif thermostat in _MD_ONLY_THERMOSTATS:
        steps = int(calc.get("ions", "nraise") or 1)
        if steps < MIN_COUPLING_STEPS:
            yield Issue(
                "warning",
                "md.thermostat_strong",
                f"The thermostat acts within {steps} step{'s' if steps != 1 else ''} (nraise), "
                "which changes the velocities more than the forces do. Give it about 100 fs.",
                "ions.nraise",
            )
    velocities = str(calc.get("ions", "ion_velocities") or "default").lower()
    if thermostat == "not_controlled" and velocities == "default":
        yield Issue(
            "warning",
            "md.from_rest",
            "The atoms start at rest, so an ideal crystal does not move at all. Give a starting "
            "temperature (ion_temperature = 'initial').",
            "ions.ion_temperature",
        )


def _magnetism_checks(calc: PwCalculation) -> Iterator[Issue]:
    if calc.get("system", "nspin") != 2:
        moments = calc.structure.magmoms
        has_moments = moments is not None and bool(np.any(np.abs(moments) > 0))
        magnetic = [e for e in MAGNETIC_ELEMENTS if e in calc.structure.elements]
        if magnetic and not has_moments and calc.get("system", "noncolin") is not True:
            yield Issue(
                "info",
                "magnetism.suggest_spin",
                f"{', '.join(magnetic)} {'is' if len(magnetic) == 1 else 'are'} usually "
                "magnetic, but this run is not spin-polarized. To find a magnetic ground state, "
                "give the atoms initial moments (or set nspin=2 and starting_magnetization). Cr "
                "and Mn are often antiferromagnetic: use distinct kinds.",
                "system.nspin",
            )
        return
    starting = dict(calc.per_kind.get("starting_magnetization", {}))
    indexed = [
        v
        for k, v in calc.params().get("system", {}).items()
        if k.startswith("starting_magnetization(")
    ]
    nonzero = any(abs(float(v)) > 0 for v in [*starting.values(), *indexed])
    if not nonzero and calc.get("system", "tot_magnetization") is None:
        yield Issue(
            "warning",
            "magnetism.no_starting_moment",
            "nspin=2 without a nonzero starting_magnetization or tot_magnetization converges "
            "to a non-magnetic solution. Set initial moments on the atoms.",
            "system.nspin",
        )
    s = calc.structure
    if s.magmoms is not None:
        seen: dict[str, float] = {}
        for kind, m in zip(s.kinds, s.magmoms, strict=True):
            if kind in seen and abs(seen[kind] - float(m)) > 1e-3:
                element = s.kind_table()[kind]
                groups = moment_groups(
                    [float(x) for e, x in zip(s.symbols, s.magmoms, strict=True) if e == element]
                )
                if max(groups) + 1 > MAX_NUMBERED_KINDS:
                    yield Issue(
                        "warning",
                        "kind.label_overflow",
                        f"{element} sites have {max(groups) + 1} distinct initial moments, but "
                        f"species labels have at most 3 characters ({element}1…{element}"
                        f"{MAX_NUMBERED_KINDS}), so they cannot all get their own kind and pw.x "
                        f"uses one moment per kind. Use at most {MAX_NUMBERED_KINDS} distinct "
                        "moments per element (round them).",
                        f"kind:{kind}",
                    )
                    break
                yield Issue(
                    "warning",
                    "magnetism.kind_moments_differ",
                    f"Sites of kind {kind} have different initial moments, but pw.x sets one "
                    "starting magnetization per kind. Split them into kinds (e.g. Fe1/Fe2).",
                    f"kind:{kind}",
                )
                break
            seen.setdefault(kind, float(m))


def _occupation_checks(calc: PwCalculation) -> Iterator[Issue]:
    if calc.get("system", "occupations") == "smearing" and calc.get("system", "degauss") is None:
        yield Issue(
            "info",
            "smearing.no_degauss",
            "Smearing without degauss: pw.x's default width applies. Set degauss (e.g. 0.01 Ry).",
            "system.degauss",
        )


def _kpoint_checks(calc: PwCalculation) -> Iterator[Issue]:
    occupations = str(calc.get("system", "occupations", "smearing"))
    if occupations.startswith("tetrahedra") and not isinstance(calc.kpoints, KMesh):
        yield Issue(
            "error",
            "kpoints.tetrahedra_mesh",
            f"occupations = '{occupations}' integrates over an automatic k-point mesh, and the "
            "k-points here are a list (pw.x: 'tetrahedra need automatic k-point grid'). Use a "
            "mesh, or smearing.",
            "system.occupations",
        )
    if not isinstance(calc.kpoints, KMesh):
        return
    axes = "abc"
    for i, (n, periodic) in enumerate(zip(calc.kpoints.mesh, calc.structure.pbc, strict=True)):
        if not periodic and n > 1:
            yield Issue(
                "warning",
                "kpoints.nonperiodic",
                f"The cell is not periodic along {axes[i]}, but the mesh has {n} k-points there; "
                "use 1.",
                "kpoints",
            )


_SHELL = re.compile(r"\d[spdf]")


def _hubbard_checks(calc: PwCalculation) -> Iterator[Issue]:
    if calc.hubbard is None:
        return
    single = {kind for kind, manifold in calc.hubbard.u if _SHELL.fullmatch(manifold)}
    for kind, manifold in sorted(calc.hubbard.u):
        first, _, second = manifold.partition("-")
        if not (
            _SHELL.fullmatch(first)
            and (not second or (_SHELL.fullmatch(second) and kind in single))
        ):
            yield Issue(
                "error",
                "hubbard.manifold",
                f"HUBBARD U {kind}-{manifold or '?'}: the manifold must be a shell such as 3d or "
                "2p (a second U line of the same kind may name two, e.g. 3p-3s); pw.x stops here.",
                "hubbard",
            )
    for kind, _manifold in calc.hubbard.u:
        if kind not in calc.species:
            yield Issue(
                "error",
                "kind.unknown",
                f"HUBBARD U is set for kind {kind!r}, which is not in the structure "
                f"(kinds: {', '.join(calc.species)}).",
                f"kind:{kind}",
            )


__all__ = ["CLOSE_CONTACT_FACTOR", "MIN_DISTANCE", "validate_pw"]
