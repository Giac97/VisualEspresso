# SPDX-License-Identifier: GPL-3.0-or-later
"""hp.x (QE's HP package): Hubbard U from density-functional perturbation theory (M5 WP5).

hp.x reads an SCF whose HUBBARD card lists the manifolds to compute U for. A manifold is a
Hubbard one only with U ≠ 0, so manifolds without a U get :data:`SEED_U_EV` (QE's examples
use 0.0001 eV); a finite U computes U at that DFT+U ground state. hp.x also needs the Hubbard
atoms first in ``ATOMIC_POSITIONS`` and a tightly converged SCF. :func:`hp_root` gives such
a calculation, and :func:`hp_issues` lists hp.x's own refusals (``HP/src/hp_readin.f90`` and
``hp_init.f90``, QE 7.5).

hp.x writes ``<prefix>.Hubbard_parameters.dat`` in its working directory, with a table of U
per site (:func:`parse_hubbard_parameters`). Sites of one kind that hp.x finds equivalent get
one value; sites it splits into new types (different occupations) may get different ones.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pwgui.core.qe.kpoints import KGamma, mesh_from_spacing
from pwgui.core.qe.pw_input import HubbardSpec, PwCalculation
from pwgui.core.qe.pw_rules import hubbard_manifold, is_hybrid
from pwgui.core.qe.validate import Issue
from pwgui.core.structure.model import Structure
from pwgui.errors import PwguiError

#: U (eV) that makes a manifold a Hubbard one without changing the ground state (QE's examples)
SEED_U_EV = 1e-4
#: pw.x conv_thr (Ry) of the SCF below hp.x: the response needs an accurate ground state
SCF_CONV_THR_RY = 1e-10
#: q-point spacing (Å⁻¹, with 2π, like the k-spacing). The q-mesh is the supercell that isolates
#: a perturbed atom: its images are about 2π/spacing apart (≈ 6 Å here). QE's examples use 2×2×2
#: whatever the cell (this gives NiO 3×3×3, CrI3 2×2×2); converge it like the k-points.
DEFAULT_Q_SPACING = 1.0
#: hp.x conv_thr_chi (its default is 1e-5; QE's examples use 1e-8)
DEFAULT_CONV_THR_CHI = 1e-6
#: Hubbard projectors hp.x implements
HP_PROJECTORS = frozenset({"atomic", "ortho-atomic"})
#: meta-GGA functionals (input_dft), which hp.x refuses
META_GGAS = frozenset({"tpss", "m06l", "tb09", "scan", "rscan", "r2scan"})
#: differences of U (eV) between sites of one kind below this are noise
SAME_U_EV = 0.01

PARAMETERS_SUFFIX = ".Hubbard_parameters.dat"


class HpOutputError(PwguiError):
    """hp.x's results are missing or unreadable."""


# ---------------------------------------------------------------------- the SCF below hp.x
def hubbard_kinds(calc: PwCalculation) -> set[str]:
    return {kind for kind, _manifold in calc.hubbard.u} if calc.hubbard is not None else set()


def default_manifolds(structure: Structure) -> dict[tuple[str, str], float]:
    """The d and f manifolds of the structure's kinds (transition metals, lanthanides,
    actinides) with U = 0: what hp.x computes when no manifold is listed."""
    table = structure.kind_table()
    out: dict[tuple[str, str], float] = {}
    for kind in structure.species:
        manifold = hubbard_manifold(table[kind])
        if manifold.endswith(("d", "f")):
            out[(kind, manifold)] = 0.0
    return out


def hubbard_first(structure: Structure, kinds: set[str]) -> Structure:
    """``structure`` with the atoms of ``kinds`` first (in their order), then the others."""
    order = [i for i, k in enumerate(structure.kinds) if k in kinds]
    order += [i for i, k in enumerate(structure.kinds) if k not in kinds]
    if order == list(range(structure.nat)):
        return structure
    return structure.with_order(order, op="hubbard_atoms_first")


def seeded(hubbard: HubbardSpec) -> HubbardSpec:
    """``hubbard`` with :data:`SEED_U_EV` for manifolds without a U."""
    u = {key: (value if value else SEED_U_EV) for key, value in hubbard.u.items()}
    return dataclasses.replace(hubbard, u=u)


def hp_root(calc: PwCalculation) -> PwCalculation:
    """``calc`` made fit for hp.x: Hubbard atoms first, seeded U, conv_thr at most
    :data:`SCF_CONV_THR_RY`. Without a HUBBARD card, the :func:`default_manifolds`; unchanged
    when there are none (hp_issues then says why)."""
    if calc.hubbard is None or not calc.hubbard.u:
        defaults = default_manifolds(calc.structure)
        if not defaults:
            return calc
        calc = dataclasses.replace(calc, hubbard=HubbardSpec("ortho-atomic", defaults))
    assert calc.hubbard is not None
    structure = hubbard_first(calc.structure, hubbard_kinds(calc))
    params = {namelist: dict(values) for namelist, values in calc.params().items()}
    electrons = params.setdefault("electrons", {})
    conv = electrons.get("conv_thr")
    if not isinstance(conv, int | float) or conv > SCF_CONV_THR_RY:
        electrons["conv_thr"] = SCF_CONV_THR_RY
    return dataclasses.replace(
        calc, structure=structure, parameters=params, hubbard=seeded(calc.hubbard)
    )


def q_mesh(structure: Structure, spacing: float = DEFAULT_Q_SPACING) -> tuple[int, int, int]:
    """hp.x's q-point mesh (nq1, nq2, nq3) for a spacing in Å⁻¹ (2π included)."""
    return mesh_from_spacing(structure.cell, spacing, structure.pbc)


def hp_parameters(
    structure: Structure,
    q_spacing: float = DEFAULT_Q_SPACING,
    conv_thr_chi: float = DEFAULT_CONV_THR_CHI,
) -> dict[str, dict[str, Any]]:
    """The ``&inputhp`` values PWGui sets (the writer adds prefix and outdir)."""
    nq = q_mesh(structure, q_spacing)
    return {"inputhp": {"nq1": nq[0], "nq2": nq[1], "nq3": nq[2], "conv_thr_chi": conv_thr_chi}}


def hp_issues(parent: PwCalculation) -> Iterator[Issue]:
    """hp.x's refusals of ``parent`` (QE 7.5 ``hp_readin.f90``, ``hp_init.f90``)."""
    hubbard = parent.hubbard
    if hubbard is None or not any(hubbard.u.values()):
        yield Issue(
            "error",
            "hp.no_hubbard",
            "hp.x needs a HUBBARD card with the manifolds to compute U for (e.g. U Ni-3d "
            "0.0001): add them in the Hubbard section; hp.x stops otherwise.",
            "hubbard",
        )
        return
    if hubbard.projector not in HP_PROJECTORS:
        yield Issue(
            "error",
            "hp.projector",
            f"hp.x implements only atomic and ortho-atomic projectors, not "
            f"{hubbard.projector}: choose ortho-atomic.",
            "hubbard",
        )
    per_kind: dict[str, int] = {}
    for kind, _manifold in hubbard.u:
        per_kind[kind] = per_kind.get(kind, 0) + 1
    for kind in sorted(k for k, n in per_kind.items() if n > 1):
        yield Issue(
            "error",
            "hp.two_channels",
            f"Kind {kind} has two Hubbard manifolds; hp.x computes one per kind (two "
            "channels per type are not implemented). Keep one.",
            f"kind:{kind}",
        )
    kinds = hubbard_kinds(parent)
    flags = [k in kinds for k in parent.structure.kinds]
    if flags != sorted(flags, reverse=True):
        yield Issue(
            "error",
            "hp.order",
            "hp.x needs the Hubbard atoms first in ATOMIC_POSITIONS (it stops with 'All Hubbard "
            "atoms must be listed first'); PWGui's Hubbard U workflow orders them so.",
            "structure",
        )
    system = parent.params().get("system", {})
    occupations = str(system.get("occupations", "fixed")).lower()
    if occupations.startswith("tetrahedra"):
        yield Issue(
            "error",
            "hp.tetrahedra",
            "hp.x does not support tetrahedra: use smearing (metals) or fixed occupations.",
            "system.occupations",
        )
    if occupations == "from_input":
        yield Issue(
            "error",
            "hp.occupations",
            "hp.x refuses occupations = 'from_input' (arbitrary occupations).",
            "system.occupations",
        )
    if isinstance(parent.kpoints, KGamma):
        yield Issue(
            "error",
            "hp.gamma",
            "hp.x cannot start from a Γ-only (gamma tricks) run: use a k-point mesh.",
            "kpoints",
        )
    dft = str(system.get("input_dft", "") or "").lower()
    if dft and is_hybrid(dft):
        yield Issue(
            "error",
            "hp.hybrid",
            f"hp.x does not support hybrid functionals ({dft}): use the semilocal one.",
            "system.input_dft",
        )
    if dft in META_GGAS:
        yield Issue(
            "error",
            "hp.meta_gga",
            f"hp.x does not support meta-GGA functionals ({dft}).",
            "system.input_dft",
        )
    if str(system.get("constrained_magnetization", "none")).lower() != "none":
        yield Issue(
            "error",
            "hp.constrained",
            "hp.x does not support constrained magnetization.",
            "system.constrained_magnetization",
        )
    if str(system.get("assume_isolated", "none")).lower() == "2d":
        yield Issue(
            "error",
            "hp.cutoff_2d",
            "hp.x does not support the 2D Coulomb cutoff (assume_isolated = '2D').",
            "system.assume_isolated",
        )


# ---------------------------------------------------------------------- results
@dataclass(frozen=True)
class HubbardSite:
    """One row of hp.x's table: a Hubbard atom (1-based ``site``), its kind and the kind hp.x
    put it in (``new_kind``: equivalent sites share one), and U (eV)."""

    site: int
    kind: str
    spin: int
    new_kind: str
    manifold: str | None  # QE ≥ 7.3 prints it
    u_ev: float


@dataclass(frozen=True)
class HubbardResult:
    sites: tuple[HubbardSite, ...]

    def u_by_kind(self) -> dict[str, float]:
        """U per original kind (the mean of its sites)."""
        values: dict[str, list[float]] = {}
        for s in self.sites:
            values.setdefault(s.kind, []).append(s.u_ev)
        return {kind: float(np.mean(v)) for kind, v in values.items()}

    def split_kinds(self) -> list[str]:
        """Kinds whose sites got different U (hp.x split them by occupation)."""
        out = []
        for kind in dict.fromkeys(s.kind for s in self.sites):
            u = [s.u_ev for s in self.sites if s.kind == kind]
            if max(u) - min(u) > SAME_U_EV:
                out.append(kind)
        return out

    def hubbard(self, spec: HubbardSpec) -> HubbardSpec:
        """``spec`` (the SCF's card) with the computed U of each of its kinds, to the meV."""
        u = self.u_by_kind()
        values = {(k, m): round(u[k], 3) if k in u else v for (k, m), v in spec.u.items()}
        return dataclasses.replace(spec, u=values)

    def to_json(self) -> list[dict[str, Any]]:
        return [dataclasses.asdict(s) for s in self.sites]

    @classmethod
    def from_json(cls, data: Sequence[Mapping[str, Any]]) -> HubbardResult:
        return cls(
            tuple(
                HubbardSite(
                    int(d["site"]),
                    str(d["kind"]),
                    int(d["spin"]),
                    str(d["new_kind"]),
                    None if d.get("manifold") is None else str(d["manifold"]),
                    float(d["u_ev"]),
                )
                for d in data
            )
        )


_ROW = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+(\S+)\s+(-?\d+)\s+(\d+)\s+(\S+)\s+(?:(\d[spdf])\s+)?(-?\d+\.\d+)\s*$"
)


def parse_hubbard_parameters(text: str) -> HubbardResult:
    """The U table of ``<prefix>.Hubbard_parameters.dat`` (hp_postproc.f90's format).
    Raises HpOutputError when there is none."""
    sites: list[HubbardSite] = []
    lines = iter(text.splitlines())
    for line in lines:
        if "Hubbard U parameters:" in line:
            break
    else:
        raise HpOutputError("No 'Hubbard U parameters' table: hp.x did not finish.")
    for line in lines:
        if "Hubbard U (eV)" in line or not line.strip():
            if sites:
                break
            continue
        match = _ROW.match(line)
        if match is None:
            break
        site, _type, kind, spin, _new_type, new_kind, manifold, u = match.groups()
        sites.append(HubbardSite(int(site), kind, int(spin), new_kind, manifold, float(u)))
    if not sites:
        raise HpOutputError("The 'Hubbard U parameters' table is empty.")
    return HubbardResult(tuple(sites))


def read_hubbard_parameters(directory: str | Path) -> HubbardResult:
    """hp.x's results in ``directory`` (its working directory)."""
    files = sorted(Path(directory).glob(f"*{PARAMETERS_SUFFIX}"))
    if len(files) != 1:
        what = "no" if not files else f"{len(files)}"
        raise HpOutputError(f"{directory}: {what} *{PARAMETERS_SUFFIX} file(s), expected one.")
    return parse_hubbard_parameters(files[0].read_text(encoding="utf-8", errors="replace"))


__all__ = [
    "DEFAULT_CONV_THR_CHI",
    "DEFAULT_Q_SPACING",
    "SCF_CONV_THR_RY",
    "SEED_U_EV",
    "HpOutputError",
    "HubbardResult",
    "HubbardSite",
    "default_manifolds",
    "hp_issues",
    "hp_parameters",
    "hp_root",
    "hubbard_first",
    "parse_hubbard_parameters",
    "q_mesh",
    "read_hubbard_parameters",
    "seeded",
]
