# SPDX-License-Identifier: GPL-3.0-or-later
"""Immutable crystal structure with QE species labels (kinds), constraints and initial moments.

Units: Å for cell and positions, μB for moments. A :class:`Structure` is never modified: every edit
returns a new one whose provenance points to the parent's :attr:`Structure.id`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from ase import Atoms
from ase.data import atomic_masses, atomic_numbers, chemical_symbols
from numpy.typing import ArrayLike, NDArray

from pwgui.errors import StructureError

#: Rounding used for the content hash, so tiny float noise between formats does not change the id.
ID_DECIMALS_ANG = 8
ID_DECIMALS_MAGMOM = 6
MAX_KIND_LENGTH = 3  # QE: "max total length cannot exceed 3 characters"
_AMU_G = 1.66053906660e-24  # g
_KIND_SUFFIX = re.compile(r"^([0-9A-Za-z]|[_-][0-9A-Za-z_-]*)?$")


def element_of_kind(label: str) -> str | None:
    """Element QE infers from a species label (as ``atomic_number`` in QE does).

    The first two characters are tried as a symbol (``Fe1`` → Fe, ``Co`` → Co), then the first one
    (``C1``, ``C_h`` → C). None if neither is an element.
    """
    if not label:
        return None
    two = label[:2].capitalize()
    if len(label) >= 2 and label[1].isalpha() and atomic_numbers.get(two, 0) > 0:
        return two
    one = label[0].upper()
    return one if atomic_numbers.get(one, 0) > 0 else None  # "X" (Z=0) is not an element


def check_kind(label: str, element: str) -> None:
    """Raise StructureError unless ``label`` is a valid QE species label for ``element``."""
    if not label or len(label) > MAX_KIND_LENGTH:
        raise StructureError(
            f"Species label {label!r} must have 1 to {MAX_KIND_LENGTH} characters (QE limit), "
            f"e.g. {element}, {element}1 or {element}_a."
        )
    inferred = element_of_kind(label)
    if inferred != element:
        raise StructureError(
            f"Species label {label!r} is read by QE as {inferred or 'no element'}, but the site is "
            f"{element}. Start the label with {element!r}, e.g. {element}1."
        )
    if not _KIND_SUFFIX.match(label[len(element) :]):
        raise StructureError(
            f"Species label {label!r}: after the symbol QE allows one digit or letter, or '_'/'-' "
            f"followed by characters (e.g. {element}1, {element}_h)."
        )


#: version of :meth:`Structure.to_dict` output
STRUCTURE_FORMAT = 1


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _frozen(array: ArrayLike, dtype: Any, shape: tuple[int, ...], what: str) -> NDArray[Any]:
    out = np.array(array, dtype=dtype, copy=True)
    if out.shape != shape:
        raise StructureError(f"{what} has shape {out.shape}, expected {shape}.")
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class Structure:
    """A periodic (or boxed) atomic structure. Construct with :meth:`from_ase` or the fields."""

    cell: NDArray[np.float64]  # (3, 3) Å, rows are lattice vectors
    positions: NDArray[np.float64]  # (nat, 3) cartesian Å
    numbers: NDArray[np.int64]  # (nat,) atomic numbers
    pbc: tuple[bool, bool, bool] = (True, True, True)
    kinds: tuple[str, ...] = ()  # QE species label per site; default: chemical symbols
    fixed: NDArray[np.bool_] | None = None  # (nat, 3) True = frozen cartesian component
    magmoms: NDArray[np.float64] | None = None  # (nat,) initial collinear moments, μB
    label: str = ""
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        numbers = np.array(self.numbers, dtype=np.int64, copy=True).reshape(-1)
        nat = len(numbers)
        if nat == 0:
            raise StructureError("A structure needs at least one atom.")
        if np.any(numbers < 1) or np.any(numbers >= len(chemical_symbols)):
            raise StructureError("Atomic numbers must be between 1 and 118.")
        numbers.setflags(write=False)
        set_ = object.__setattr__
        set_(self, "numbers", numbers)
        set_(self, "cell", _frozen(self.cell, np.float64, (3, 3), "cell"))
        set_(self, "positions", _frozen(self.positions, np.float64, (nat, 3), "positions"))
        set_(self, "pbc", tuple(bool(p) for p in self.pbc))
        if len(self.pbc) != 3:
            raise StructureError("pbc must have three entries.")
        if abs(float(np.linalg.det(self.cell))) < 1e-6:
            raise StructureError(
                "The cell is singular (zero volume). QE needs a full 3D cell: put molecules or "
                "slabs in a box with vacuum."
            )
        symbols = [chemical_symbols[z] for z in numbers]
        kinds = tuple(self.kinds) if self.kinds else tuple(symbols)
        if len(kinds) != nat:
            raise StructureError(f"{len(kinds)} species labels for {nat} atoms.")
        for kind, symbol in zip(kinds, symbols, strict=True):
            check_kind(kind, symbol)
        set_(self, "kinds", kinds)
        fixed = np.zeros((nat, 3), bool) if self.fixed is None else self.fixed
        set_(self, "fixed", _frozen(fixed, np.bool_, (nat, 3), "fixed"))
        if self.magmoms is not None:
            set_(self, "magmoms", _frozen(self.magmoms, np.float64, (nat,), "magmoms"))
        set_(self, "provenance", MappingProxyType(dict(self.provenance)))

    # ------------------------------------------------------------------ conversion
    @classmethod
    def from_ase(
        cls,
        atoms: Atoms,
        *,
        kinds: Sequence[str] | None = None,
        label: str = "",
        provenance: Mapping[str, Any] | None = None,
    ) -> Structure:
        """Copy an ASE Atoms (constraints → ``fixed``, initial magmoms → ``magmoms``)."""
        from pwgui.core.structure.io import fixed_from_constraints, magmoms_from_atoms

        if kinds is None and "kinds" in atoms.arrays:
            kinds = [str(k) for k in atoms.arrays["kinds"]]
        return cls(
            cell=atoms.cell[:],
            positions=atoms.positions,
            numbers=atoms.numbers,
            pbc=(bool(atoms.pbc[0]), bool(atoms.pbc[1]), bool(atoms.pbc[2])),
            kinds=tuple(kinds or ()),
            fixed=fixed_from_constraints(atoms),
            magmoms=magmoms_from_atoms(atoms),
            label=label,
            provenance=provenance or {},
        )

    def to_ase(self) -> Atoms:
        """A new ASE Atoms (fixed → FixCartesian, kinds in ``arrays['kinds']``)."""
        from ase.constraints import FixCartesian

        atoms = Atoms(numbers=self.numbers, positions=self.positions, cell=self.cell, pbc=self.pbc)
        if self.kinds != tuple(self.symbols):
            atoms.new_array("kinds", np.array(self.kinds, dtype=f"U{MAX_KIND_LENGTH}"))
        if self.magmoms is not None:
            atoms.set_initial_magnetic_moments(self.magmoms)
        assert self.fixed is not None
        rows = np.flatnonzero(self.fixed.any(axis=1))
        if len(rows):
            atoms.set_constraint([FixCartesian(int(i), self.fixed[i]) for i in rows])
        return atoms

    def to_dict(self) -> dict[str, Any]:
        """Exact, JSON-compatible form (floats keep all digits; :meth:`from_dict` inverts it)."""
        assert self.fixed is not None
        data: dict[str, Any] = {
            "format": STRUCTURE_FORMAT,
            "label": self.label,
            "cell": self.cell.tolist(),
            "positions": self.positions.tolist(),
            "numbers": self.numbers.tolist(),
            "pbc": list(self.pbc),
            "kinds": list(self.kinds),
            "fixed": self.fixed.tolist() if self.fixed.any() else None,
            "magmoms": None if self.magmoms is None else self.magmoms.tolist(),
            "provenance": _jsonable(dict(self.provenance)),
        }
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Structure:
        if data.get("format") != STRUCTURE_FORMAT:
            raise StructureError(
                f"Unsupported structure format {data.get('format')!r} (this PWGui reads "
                f"{STRUCTURE_FORMAT}); it was written by a newer version."
            )
        try:
            pbc = data["pbc"]
            return cls(
                cell=np.array(data["cell"], dtype=float),
                positions=np.array(data["positions"], dtype=float),
                numbers=np.array(data["numbers"], dtype=np.int64),
                pbc=(bool(pbc[0]), bool(pbc[1]), bool(pbc[2])),
                kinds=tuple(data.get("kinds") or ()),
                fixed=None if data.get("fixed") is None else np.array(data["fixed"], dtype=bool),
                magmoms=None if data.get("magmoms") is None else np.array(data["magmoms"], float),
                label=str(data.get("label", "")),
                provenance=dict(data.get("provenance") or {}),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise StructureError(f"Malformed structure data ({exc}).") from None

    # ------------------------------------------------------------------ identity
    @property
    def id(self) -> str:
        """Content hash (sha256, hex) of cell, positions, numbers, kinds, fixed, magmoms, pbc.

        Label and provenance are not part of it. Values are rounded (1e-8 Å, 1e-6 μB).
        """
        h = hashlib.sha256()

        def add_floats(values: NDArray[Any], decimals: int) -> None:
            h.update((np.round(values, decimals) + 0.0).astype("<f8").tobytes())

        add_floats(self.cell, ID_DECIMALS_ANG)
        add_floats(self.positions, ID_DECIMALS_ANG)
        h.update(self.numbers.astype("<i8").tobytes())
        h.update("\0".join(self.kinds).encode())
        assert self.fixed is not None
        h.update(self.fixed.astype(np.uint8).tobytes())
        h.update(bytes(int(p) for p in self.pbc))
        if self.magmoms is not None:
            h.update(b"m")
            add_floats(self.magmoms, ID_DECIMALS_MAGMOM)
        return h.hexdigest()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Structure) and other.id == self.id

    def __hash__(self) -> int:
        return hash(self.id)

    def __repr__(self) -> str:
        return f"Structure({self.formula!r}, nat={self.nat}, id={self.id[:12]})"

    # ------------------------------------------------------------------ properties
    @property
    def nat(self) -> int:
        return len(self.numbers)

    @property
    def symbols(self) -> list[str]:
        return [chemical_symbols[z] for z in self.numbers]

    @property
    def elements(self) -> list[str]:
        """Distinct elements in order of first appearance."""
        return list(dict.fromkeys(self.symbols))

    @property
    def species(self) -> list[str]:
        """Distinct kinds in order of first appearance (the QE ``ATOMIC_SPECIES`` order)."""
        return list(dict.fromkeys(self.kinds))

    def kind_table(self) -> dict[str, str]:
        """kind → element."""
        return {k: s for k, s in zip(self.kinds, self.symbols, strict=True)}

    @property
    def formula(self) -> str:
        """Hill formula, e.g. ``Fe2O3``."""
        return str(Atoms(numbers=self.numbers).get_chemical_formula(mode="hill"))

    @property
    def volume(self) -> float:
        """Å³"""
        return abs(float(np.linalg.det(self.cell)))

    @property
    def density(self) -> float:
        """g/cm³, using standard atomic masses."""
        mass = float(atomic_masses[self.numbers].sum()) * _AMU_G
        return mass / (self.volume * 1e-24)

    @property
    def scaled_positions(self) -> NDArray[np.float64]:
        """Fractional coordinates (not wrapped)."""
        return np.asarray(np.linalg.solve(self.cell.T, self.positions.T).T, dtype=np.float64)

    def cellpar(self) -> tuple[float, float, float, float, float, float]:
        """a, b, c (Å), α, β, γ (degrees)."""
        from ase.geometry import cell_to_cellpar

        a, b, c, alpha, beta, gamma = (float(x) for x in cell_to_cellpar(self.cell))
        return a, b, c, alpha, beta, gamma

    # ------------------------------------------------------------------ edits (new versions)
    def replace(self, *, op: str, **changes: Any) -> Structure:
        """New structure with ``changes`` applied; provenance records this one as parent."""
        allowed = {"cell", "positions", "numbers", "pbc", "kinds", "fixed", "magmoms", "label"}
        unknown = set(changes) - allowed
        if unknown:
            raise TypeError(f"Unknown Structure fields: {', '.join(sorted(unknown))}")
        if "numbers" in changes and "kinds" not in changes:
            changes["kinds"] = ()  # relabel from the new elements
        return dataclasses.replace(self, **changes, provenance={"parent": self.id, "op": op})

    def with_kinds(self, kinds: Sequence[str]) -> Structure:
        return self.replace(op="set_kinds", kinds=tuple(kinds))

    def with_magmoms(self, magmoms: Sequence[float] | None) -> Structure:
        return self.replace(op="set_magmoms", magmoms=None if magmoms is None else tuple(magmoms))

    def with_kinds_from_magmoms(self, tol: float = 0.1) -> Structure:
        """Split each element into kinds by distinct initial moment (needed for AFM in QE).

        Moments within ``tol`` μB share a kind. Elements with a single moment keep the plain
        symbol; otherwise kinds are numbered ``Fe1``, ``Fe2``, … in order of first appearance.
        """
        if self.magmoms is None:
            return self
        kinds = list(self.symbols)
        for element in self.elements:
            sites = [i for i, s in enumerate(self.symbols) if s == element]
            groups: list[float] = []
            index_of: dict[int, int] = {}
            for i in sites:
                m = float(self.magmoms[i])
                for g, ref in enumerate(groups):
                    if abs(m - ref) <= tol:
                        index_of[i] = g
                        break
                else:
                    groups.append(m)
                    index_of[i] = len(groups) - 1
            if len(groups) == 1:
                continue
            if len(groups) > 9:  # one digit after the symbol (QE label rule)
                raise StructureError(
                    f"{element} has {len(groups)} distinct moments; QE species labels allow at "
                    f"most 9 numbered kinds per element ({element}1…{element}9). Increase the "
                    "tolerance or round the moments."
                )
            for i in sites:
                kinds[i] = f"{element}{index_of[i] + 1}"
        if tuple(kinds) == self.kinds:
            return self
        return self.replace(op="kinds_from_magmoms", kinds=tuple(kinds))


__all__ = ["Structure", "check_kind", "element_of_kind"]
