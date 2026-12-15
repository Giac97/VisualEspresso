# SPDX-License-Identifier: GPL-3.0-or-later
"""Built-in example structures (welcome page, tests, tutorials)."""

from __future__ import annotations

from collections.abc import Callable

from ase.build import bulk

from pwgui.core.structure.model import Structure


def _si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


def _al() -> Structure:
    return Structure.from_ase(bulk("Al", "fcc", a=4.05), label="Al")


def _fe() -> Structure:
    atoms = bulk("Fe", "bcc", a=2.87)
    atoms.set_initial_magnetic_moments([2.5])
    return Structure.from_ase(atoms, label="Fe")


def _nacl() -> Structure:
    return Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True), label="NaCl")


EXAMPLES: dict[str, Callable[[], Structure]] = {
    "Si (diamond)": _si,
    "Al (fcc)": _al,
    "Fe (bcc, magnetic)": _fe,
    "NaCl (rocksalt, conventional)": _nacl,
}


def example(name: str) -> Structure:
    """One of :data:`EXAMPLES`, with provenance ``{"source": "example"}``."""
    s = EXAMPLES[name]()
    return Structure(
        cell=s.cell,
        positions=s.positions,
        numbers=s.numbers,
        pbc=s.pbc,
        kinds=s.kinds,
        fixed=s.fixed,
        magmoms=s.magmoms,
        label=s.label,
        provenance={"source": "example", "name": name},
    )


__all__ = ["EXAMPLES", "example"]
