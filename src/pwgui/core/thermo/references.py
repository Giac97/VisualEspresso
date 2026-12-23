# SPDX-License-Identifier: GPL-3.0-or-later
"""Reference runs a phase diagram lacks (M5 WP6a): the gas molecule in a box and the element bulk.

``missing_references`` lists them for a system; ``reference_calculation`` builds each one with
the settings of a phase (functional, cutoffs, pseudopotentials, spin, Hubbard U), because energies
of different methods cannot be compared (``compat``). Molecules run at the Γ point; the bulk is
ASE's default reference structure for the element at its tabulated lattice constant. It is not
relaxed: refine it (a relaxation, a better cell) and pick that run as the reference if you
want more than a quick diagram.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

from pwgui.core.qe.kpoints import KGamma
from pwgui.core.qe.options import build_pw, options_from
from pwgui.core.qe.pseudos import PseudoInfo
from pwgui.core.qe.pw_input import HubbardSpec, PwCalculation
from pwgui.core.structure.build import molecule_in_box
from pwgui.core.structure.model import Structure
from pwgui.core.thermo.phases import System, ThermoError
from pwgui.errors import PwguiError


@dataclass(frozen=True)
class ReferencePlan:
    """A reference run to queue: the reservoir's species, what it is, and its structure."""

    species: str
    kind: str  # "gas", "solid" or "free"
    gas: str | None
    structure: Structure
    label: str


def element_bulk(element: str) -> Structure:
    """ASE's reference-state bulk of ``element`` (primitive cell, tabulated lattice constant)."""
    from ase.build import bulk

    try:
        atoms = bulk(element)
    except (ValueError, KeyError, RuntimeError, PwguiError) as exc:
        raise ThermoError(
            f"No default bulk structure for {element} ({exc}): build one and pick its run as "
            "the reference.",
            "thermo.no_default_bulk",
        ) from None
    return Structure.from_ase(
        atoms,
        label=f"{element} bulk (reference)",
        provenance={"op": "reference bulk", "params": {"element": element}},
    )


def missing_references(system: System) -> list[ReferencePlan]:
    """The reservoirs with no reference run chosen, as runs to queue."""
    plans = []
    for r in system.spec.reservoirs:
        if r.reference is not None or r.species in system.references:
            continue
        if r.kind == "gas":
            if r.gas is None:
                raise ThermoError(f"The {r.species} reservoir names no gas.", "thermo.no_gas")
            plans.append(
                ReferencePlan(
                    r.species, "gas", r.gas, molecule_in_box(r.gas), f"{r.gas} in a box (reference)"
                )
            )
        else:
            plans.append(
                ReferencePlan(r.species, r.kind, None, element_bulk(r.species), f"{r.species} bulk")
            )
    return plans


def _hubbard_for(templates: Sequence[PwCalculation], structure: Structure) -> HubbardSpec | None:
    """The phases' U on the elements of ``structure`` (the first template with one wins)."""
    for template in templates:
        if template.hubbard is None:
            continue
        u: dict[tuple[str, str], float] = {}
        for (kind, manifold), value in template.hubbard.u.items():
            element = template.pseudos[kind].element
            if element in structure.elements:
                u.setdefault((element, manifold), value)
        if u:
            return HubbardSpec(template.hubbard.projector, u)
    return None


def reference_calculation(templates: Sequence[PwCalculation], plan: ReferencePlan) -> PwCalculation:
    """The run for ``plan`` with the method of ``templates`` (the phases' calculations): the
    first one's functional, cutoffs and smearing, and the pseudopotential of each element from
    whichever template has it. Molecules use the Γ point."""
    template = templates[0]
    options, _notes = options_from(template)
    params = template.params().get("system", {})
    options = dataclasses.replace(
        options,
        calculation="scf",
        properties=(),
        study=None,
        hubbard=_hubbard_for(templates, plan.structure),
        ecutwfc_ry=float(params["ecutwfc"]) if "ecutwfc" in params else options.ecutwfc_ry,
        ecutrho_ry=float(params["ecutrho"]) if "ecutrho" in params else options.ecutrho_ry,
        kpoints=KGamma() if plan.kind == "gas" else None,
        dipole_correction="off",
        title=plan.label,
    )
    by_element: dict[str, PseudoInfo] = {}
    for tpl in reversed(templates):  # the first template's file wins
        by_element.update({info.element: info for info in tpl.pseudos.values()})
    elements = sorted(set(plan.structure.elements))
    missing = [e for e in elements if e not in by_element]
    if missing:
        raise ThermoError(
            f"No pseudopotential for {', '.join(missing)} among the phases' runs, so the "
            f"{plan.label} run would use another method. Run a phase with it, or set the "
            "reference up by hand.",
            "thermo.reference_pseudo",
        )
    return build_pw(
        plan.structure,
        {e: by_element[e] for e in elements},
        options,
        qe_version=template.qe_version,
    )
