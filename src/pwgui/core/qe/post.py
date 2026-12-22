# SPDX-License-Identifier: GPL-3.0-or-later
"""Inputs of QE's post-processing programs (``bands.x``, ``dos.x``, ``projwfc.x``, ``pp.x``,
and ``hp.x``, whose rules are in :mod:`pwgui.core.qe.hp`).

A :class:`NamelistInput` is the namelist input of one program, typed and checked against that
program's schema (built from QE's own ``.def`` files, as for pw.x). It reads the data of a
``parent`` pw.x calculation: the writer takes ``prefix`` and ``outdir`` from it and sets the output
file names that the result parsers read, so users never set those. Values are in QE's units (the
``.def`` documentation says which: dos.x's ``degauss`` is in Ry, its energies in eV).

The rules that need the parent (spin, pseudopotentials, DFT+U) are QE's own refusals, taken from
the QE 7.5 sources: ``PP/src/postproc.f90``, ``punch_plot.f90`` and ``projwfc.f90``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from pwgui.core.qe.fortran import format_value
from pwgui.core.qe.hp import hp_issues
from pwgui.core.qe.pw_checks import check_variable
from pwgui.core.qe.pw_input import DEFAULT_OUTDIR, DEFAULT_PREFIX
from pwgui.core.qe.schema.model import ProgramSchema
from pwgui.core.qe.schema.registry import load_schema
from pwgui.core.qe.validate import Issue, has_errors
from pwgui.errors import ValidationError

if TYPE_CHECKING:
    from pwgui.core.qe.pw_input import PwCalculation
    from pwgui.core.structure.model import Structure

PostProgram = Literal["bands", "dos", "projwfc", "pp", "hp", "pw2wannier90"]
POST_PROGRAMS: tuple[PostProgram, ...] = ("bands", "dos", "projwfc", "pp", "hp", "pw2wannier90")
#: the Wannier90 seed name of every workflow (``<seed>.win``, ``.nnkp``, ``.mmn``, ``.wout``, …)
WANNIER_SEEDNAME = "pwgui"

#: Variables the writer sets, per program (lower case): where the parent's data is, and the files
#: the result parsers read. ``pp.x`` always writes a 3D Gaussian cube of one quantity.
MANAGED: Mapping[PostProgram, frozenset[str]] = {
    "bands": frozenset({"prefix", "outdir", "filband"}),
    "dos": frozenset({"prefix", "outdir", "fildos"}),
    "projwfc": frozenset({"prefix", "outdir", "filpdos"}),
    "hp": frozenset({"prefix", "outdir"}),
    "pw2wannier90": frozenset({"prefix", "outdir", "seedname", "write_mmn", "write_amn"}),
    "pp": frozenset(
        {
            "prefix",
            "outdir",
            "filplot",
            "nfile",
            "filepp",
            "weight",
            "iflag",
            "output_format",
            "fileout",
        }
    ),
}

#: pp.x ``plot_num`` values (``postproc.f90``: anything else stops with "Wrong plot_num")
PP_PLOT_NUMS = frozenset({*range(26), 119, 123})
#: removed from pp.x ("polarization no longer implemented")
PP_REMOVED = frozenset({14, 15, 16})
#: refused for noncollinear spin ("not implemented yet", "elf+noncolin not yet implemented", …)
PP_NOT_NONCOLLINEAR = frozenset({3, 4, 5, 8, 19, 20, 123})
#: need noncollinear spin (magnetization; "B_xc available only when noncolin=.true.")
PP_NEEDS_NONCOLLINEAR = frozenset({13, 18})
#: all-electron reconstruction of PAW atoms only (``PAW_make_ae_charge`` skips the others)
PP_PAW_RECONSTRUCTION = frozenset({17, 21})

#: Minimum vacuum (Å) across which a work function is read off the planar-averaged potential
MIN_WORK_FUNCTION_VACUUM = 8.0

_NAME = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)")


def output_files(program: PostProgram, prefix: str, plot_num: int | None = None) -> dict[str, str]:
    """The files a program writes, by the variable that names them (relative to its directory).

    ``projwfc.x`` uses ``filpdos`` as a prefix (``<filpdos>.pdos_tot``, ``.pdos_atm#…``)."""
    if program == "bands":
        return {"filband": f"{prefix}.bands"}
    if program == "dos":
        return {"fildos": f"{prefix}.dos"}
    if program == "projwfc":
        return {"filpdos": prefix}
    if program == "hp":
        return {}  # <prefix>.Hubbard_parameters.dat, named by hp.x itself
    if program == "pw2wannier90":
        return {}  # <seedname>.mmn, .amn, .eig: named by the seed name
    tag = f"plot{plot_num}" if plot_num is not None else "plot"
    return {"filplot": f"{prefix}.{tag}", "fileout": f"{prefix}.{tag}.cube"}


@dataclass(frozen=True, eq=False)
class NamelistInput:
    """Namelist input of a post-processing program that reads ``parent``'s data.

    ``parameters`` maps namelist → variable → value (names case-insensitive, QE units). Without a
    parent, the default ``prefix``/``outdir`` are used and the parent-dependent checks are skipped.
    """

    program: PostProgram
    parameters: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    parent: PwCalculation | None = None
    qe_version: str | None = None
    #: where the parent's data is, seen from this program's directory (default: the parent's)
    outdir_override: str | None = None

    @property
    def schema(self) -> ProgramSchema:
        return load_schema(self.program, self.qe_version)

    @property
    def prefix(self) -> str:
        return str(self._parent_control().get("prefix", DEFAULT_PREFIX))

    @property
    def outdir(self) -> str:
        if self.outdir_override is not None:
            return self.outdir_override
        return str(self._parent_control().get("outdir", DEFAULT_OUTDIR))

    def _parent_control(self) -> Mapping[str, Any]:
        return self.parent.params().get("control", {}) if self.parent is not None else {}

    def params(self) -> dict[str, dict[str, Any]]:
        """The user's parameters with lower-case namelist and variable names."""
        out: dict[str, dict[str, Any]] = {}
        for namelist, values in self.parameters.items():
            target = out.setdefault(namelist.strip().lower(), {})
            for name, value in values.items():
                target[name.strip().lower()] = value
        return out

    def plot_num(self) -> int | None:
        value = self.params().get("inputpp", {}).get("plot_num")
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def output_files(self) -> dict[str, str]:
        return output_files(self.program, self.prefix, self.plot_num())

    def managed_values(self) -> dict[str, dict[str, Any]]:
        """What the writer adds: the parent's prefix and outdir, and the output file names."""
        files = self.output_files()
        first = self.schema.namelists[0].name.lower()
        values: dict[str, dict[str, Any]] = {first: {"prefix": self.prefix, "outdir": self.outdir}}
        if self.program == "pp":
            values[first]["filplot"] = files["filplot"]
            values["plot"] = {
                "nfile": 1,
                "filepp(1)": files["filplot"],
                "weight(1)": 1.0,
                "iflag": 3,
                "output_format": 6,  # Gaussian cube
                "fileout": files["fileout"],
            }
        else:
            values[first].update(files)
        if self.program == "pw2wannier90":
            values[first].update(seedname=WANNIER_SEEDNAME, write_mmn=True, write_amn=True)
        return values

    # ------------------------------------------------------------------ validation / output
    def validate(self) -> list[Issue]:
        issues = list(self._schema_checks())
        issues += _program_checks(self)
        if self.parent is not None:
            issues += _parent_checks(self, self.parent)
        return issues

    def to_text(self, force: bool = False) -> str:
        """The program's input. Raises ValidationError on error-level issues unless ``force``."""
        if not force:
            issues = self.validate()
            if has_errors(issues):
                errors = [i for i in issues if i.level == "error"]
                summary = "; ".join(i.message for i in errors[:3])
                more = f" (and {len(errors) - 3} more)" if len(errors) > 3 else ""
                raise ValidationError(
                    f"The {self.program}.x input has errors: {summary}{more}", issues
                )
        return _write(self)

    def _schema_checks(self) -> Iterator[Issue]:
        schema = self.schema
        managed = MANAGED[self.program]
        params = self.params()
        sizes = {
            name: value
            for values in params.values()
            for name, value in values.items()
            if isinstance(value, int) and not isinstance(value, bool)
        }
        sizes.setdefault("nfile", 1)

        def reason(base: str) -> str | None:
            if base.lower() not in managed:
                return None
            return (
                f"{base} is set by PWGui: {self.program}.x reads the parent calculation's prefix "
                "and outdir and writes the files the results are read from. Remove it from the "
                "parameters."
            )

        for namelist, values in params.items():
            if schema.namelist(namelist) is None:
                known = ", ".join(f"&{n.name}" for n in schema.namelists)
                yield Issue(
                    "error",
                    "schema.unknown_namelist",
                    f"&{namelist.upper()} is not a {self.program}.x namelist "
                    f"(QE {schema.qe_version}): use {known}.",
                    namelist,
                )
                continue
            for name, value in values.items():
                yield from check_variable(
                    schema, namelist, name, value, sizes, program=self.program, managed=reason
                )


# ====================================================================== rules
def _program_checks(inp: NamelistInput) -> list[Issue]:
    if inp.program != "pp":
        return []
    plot_num = inp.params().get("inputpp", {}).get("plot_num")
    where = "inputpp.plot_num"
    if plot_num is None or plot_num == -1:
        return [
            Issue(
                "error",
                "pp.plot_num_missing",
                "Set plot_num: it selects the quantity pp.x writes (0 = charge density, "
                "11 = electrostatic potential, …).",
                where,
            )
        ]
    if not isinstance(plot_num, int) or isinstance(plot_num, bool):
        return []  # a schema.type issue already
    if plot_num in PP_REMOVED:
        return [
            Issue(
                "error",
                "pp.plot_num_removed",
                f"pp.x no longer computes plot_num = {plot_num} (polarization); QE 7.5 stops "
                "with 'polarization no longer implemented'.",
                where,
            )
        ]
    if plot_num not in PP_PLOT_NUMS:
        return [
            Issue(
                "error",
                "pp.plot_num",
                f"plot_num = {plot_num} is not a pp.x quantity: use 0–25, 119 or 123.",
                where,
            )
        ]
    return []


def _parent_checks(inp: NamelistInput, parent: PwCalculation) -> list[Issue]:
    if inp.program == "projwfc":
        return list(_projwfc_checks(inp, parent))
    if inp.program == "pp":
        return list(_pp_checks(inp, parent))
    if inp.program == "hp":
        return list(hp_issues(parent))
    return []


def _spin(parent: PwCalculation) -> Literal["none", "collinear", "noncollinear"]:
    system = parent.params().get("system", {})
    if system.get("noncolin") is True:
        return "noncollinear"
    return "collinear" if system.get("nspin") == 2 else "none"


def _has_paw(parent: PwCalculation) -> bool:
    return any(
        parent.pseudos[k].pseudo_type == "PAW" for k in parent.species if k in parent.pseudos
    )


def _projwfc_checks(inp: NamelistInput, parent: PwCalculation) -> Iterator[Issue]:
    present = [(kind, parent.pseudos[kind]) for kind in parent.species if kind in parent.pseudos]
    without = [(kind, info) for kind, info in present if info.n_wfc == 0]
    if present and len(without) == len(present):
        files = ", ".join(sorted({info.filename for _, info in without}))
        yield Issue(
            "error",
            "projwfc.no_wavefunctions",
            "projwfc.x projects on the atomic wavefunctions (PP_CHI) of the pseudopotentials, "
            f"and {files} has none: it would stop with 'Cannot project on zero atomic "
            "wavefunctions!'. Choose pseudopotentials that include them (most PAW and "
            "ultrasoft files do).",
            "pseudos",
        )
    elif without:
        names = ", ".join(f"{kind} ({info.filename})" for kind, info in without)
        yield Issue(
            "warning",
            "projwfc.missing_wavefunctions",
            f"{names}: no atomic wavefunctions (PP_CHI) in the file, so these atoms get no "
            "projected DOS.",
            "pseudos",
        )
    if inp.params().get("projwfc", {}).get("pawproj") is True and not _has_paw(parent):
        yield Issue(
            "error",
            "projwfc.pawproj_not_paw",
            "pawproj = .true. projects on PAW projectors, and no pseudopotential is PAW "
            "(projwfc.x: 'option pawproj only for PAW'). Remove pawproj.",
            "projwfc.pawproj",
        )


def _pp_checks(inp: NamelistInput, parent: PwCalculation) -> Iterator[Issue]:
    plot_num = inp.plot_num()
    if plot_num is None:
        return
    where = "inputpp.plot_num"
    spin = _spin(parent)
    if spin == "noncollinear" and plot_num in PP_NOT_NONCOLLINEAR:
        yield Issue(
            "error",
            "pp.noncollinear",
            f"pp.x does not compute plot_num = {plot_num} for a noncollinear calculation "
            "(QE 7.5: 'not yet implemented').",
            where,
        )
    if spin != "noncollinear" and plot_num in PP_NEEDS_NONCOLLINEAR:
        yield Issue(
            "error",
            "pp.needs_noncollinear",
            f"plot_num = {plot_num} is a noncollinear magnetic quantity, and the parent "
            "calculation is not noncollinear (noncolin = .true.).",
            where,
        )
    if plot_num == 6 and spin != "collinear":
        yield Issue(
            "warning",
            "pp.no_spin_density",
            "plot_num = 6 (spin polarization) is zero everywhere unless the parent calculation "
            "is spin-polarized (nspin = 2).",
            where,
        )
    if plot_num in PP_PAW_RECONSTRUCTION and not _has_paw(parent):
        yield Issue(
            "warning",
            "pp.no_paw",
            f"plot_num = {plot_num} reconstructs the all-electron density of PAW atoms only, and "
            "no pseudopotential is PAW: the result is the pseudo density (plot_num = 0).",
            where,
        )
    if plot_num == 25 and parent.hubbard is None:
        yield Issue(
            "error",
            "pp.needs_hubbard",
            "plot_num = 25 writes Hubbard projectors and needs a DFT+U parent calculation "
            "(pp.x: 'plot_num=25 can be used only for DFT+Hubbard').",
            where,
        )


# ====================================================================== work function
def vacuum_widths(structure: Structure) -> tuple[float, float, float]:
    """Widest atom-free slab (Å) along each cell axis, measured perpendicular to the planes of the
    other two axes, between nuclei. A single layer along an axis gives that axis's plane spacing."""
    from pwgui.core.qe.dipole import vacuum_gaps

    a, b, c = (g.width_ang for g in vacuum_gaps(structure))
    return a, b, c


def work_function_axis(structure: Structure) -> int:
    """The cell axis with the widest vacuum (0, 1 or 2): the slab normal."""
    return int(np.argmax(vacuum_widths(structure)))


def work_function_issues(
    structure: Structure,
    axis: int | None = None,
    scf_parameters: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[Issue]:
    """Checks for a work function: a vacuum of at least :data:`MIN_WORK_FUNCTION_VACUUM` along the
    averaging axis (by default, the axis with the widest vacuum), and, given the SCF's
    parameters, a dipole correction when the slab's two surfaces differ."""
    from pwgui.core.qe import dipole

    widths = vacuum_widths(structure)
    chosen = work_function_axis(structure) if axis is None else axis
    if widths[chosen] >= MIN_WORK_FUNCTION_VACUUM:
        if (
            scf_parameters is not None
            and dipole.sawtooth_from(scf_parameters) is None
            and dipole.sides_differ(structure)
        ):
            return [
                Issue(
                    "warning",
                    "workfunction.no_dipole",
                    "The slab's two surfaces differ and the SCF has no dipole correction: the "
                    "vacuum gets an artificial field, and one work function is reported for "
                    "both sides, right for neither. Turn the dipole correction on (Auto does).",
                    "workfunction.dipole",
                )
            ]
        return []
    label = "abc"[chosen]
    if axis is None:
        return [
            Issue(
                "error",
                "workfunction.no_vacuum",
                f"A work function needs a slab with at least {MIN_WORK_FUNCTION_VACUUM:g} Å of "
                f"vacuum, and the widest gap here is {widths[chosen]:.1f} Å (along {label}). "
                "Use a slab with vacuum along one axis.",
                "structure",
            )
        ]
    best = work_function_axis(structure)
    hint = (
        f" Average along {'abc'[best]} instead ({widths[best]:.1f} Å of vacuum)."
        if widths[best] >= MIN_WORK_FUNCTION_VACUUM
        else ""
    )
    return [
        Issue(
            "error",
            "workfunction.axis_no_vacuum",
            f"The potential is averaged along {label}, which has {widths[chosen]:.1f} Å of "
            f"vacuum; at least {MIN_WORK_FUNCTION_VACUUM:g} Å is needed.{hint}",
            "workfunction.axis",
        )
    ]


# ====================================================================== writer
def _write(inp: NamelistInput) -> str:
    schema = inp.schema
    values = inp.params()
    for namelist, managed in inp.managed_values().items():
        values.setdefault(namelist, {}).update(managed)
    lines: list[str] = []
    for nl_schema in schema.namelists:
        namelist = nl_schema.name.lower()
        entries = values.get(namelist, {})
        if not entries and nl_schema is not schema.namelists[0]:
            continue
        rank = {v.name.lower(): i for i, v in enumerate(nl_schema.variables)}

        def key(name: str, rank: dict[str, int] = rank) -> tuple[int, int, str]:
            match = _NAME.match(name)
            base = match.group(1) if match else name
            return (rank.get(base, len(rank)), _index(name), name)

        lines.append(f"&{nl_schema.name}")
        for name in sorted(entries, key=key):
            match = _NAME.match(name)
            var = schema.find(match.group(1) if match else name, namelist)
            lines.append(f"  {name} = {format_value(entries[name], var.type if var else None)}")
        lines.append("/")
    return "\n".join(lines) + "\n"


def _index(name: str) -> int:
    if "(" not in name:
        return -1
    inside = name.split("(", 1)[1].rstrip(")").split(",")[0].strip()
    return int(inside) if inside.isdigit() else 0


__all__ = [
    "MANAGED",
    "MIN_WORK_FUNCTION_VACUUM",
    "POST_PROGRAMS",
    "NamelistInput",
    "PostProgram",
    "output_files",
    "vacuum_widths",
    "work_function_axis",
    "work_function_issues",
]
