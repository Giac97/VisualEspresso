# SPDX-License-Identifier: GPL-3.0-or-later
"""Parsers for the post-processing programs' files (QE 7.5, formats from their sources).

- :func:`read_dos`: dos.x's ``fildos`` (``dos.f90``): energy, DOS per spin, integrated DOS and
  the Fermi energy from the header.
- :func:`read_pdos`: projwfc.x's ``<filpdos>.pdos_tot`` and ``.pdos_atm#N(Kind)_wfc#M(l)`` files
  (``partialdos.f90``), summed by element, site or orbital.
- :func:`read_projwfc_out`: Löwdin charges and the spilling parameter from projwfc.x's output
  (``print_lowdin``), parsed by message text.
- :func:`read_cube`: pp.x's Gaussian cube files (``output_format = 6``) into :class:`VolumeData`,
  in Å and eV-based units.

Energies are in eV (the programs write eV) and densities of states in states/eV.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from pwgui.errors import PwguiError
from pwgui.units import BOHR_ANG, RY_EV

Quantity = Literal["density", "spin_density", "elf", "potential", "unknown"]
#: pp.x plot_num → what its cube holds
PLOT_QUANTITIES: Mapping[int, Quantity] = {
    0: "density",
    6: "spin_density",
    8: "elf",
    11: "potential",
    17: "density",  # all-electron (PAW), e/bohr³ like the others
    21: "density",
}
#: unit of each quantity after :func:`read_cube` converts it
QUANTITY_UNITS: Mapping[Quantity, str] = {
    "density": "e/Å³",
    "spin_density": "μB/Å³",
    "elf": "",
    "potential": "eV",
    "unknown": "",
}
L_LABELS = ("s", "p", "d", "f")


class PostOutputError(PwguiError):
    """A post-processing output file is missing or not in the expected format."""


def _rows(path: Path) -> tuple[str, NDArray[np.float64]]:
    """The ``#`` header line and the numeric table of a dos.x/projwfc.x file."""
    try:
        text = path.read_text()
    except FileNotFoundError:
        raise PostOutputError(f"{path}: no such file (did the program finish?).") from None
    except OSError as exc:
        raise PostOutputError(f"{path}: cannot read it ({exc.strerror or exc}).") from None
    lines = text.splitlines()
    if not lines or not lines[0].startswith("#"):
        raise PostOutputError(f"{path}: no '#' header line; not a dos.x or projwfc.x file.")
    header = lines[0]
    if header.lstrip("#").split()[:1] == ["ik"]:
        raise PostOutputError(f"{path}: k-resolved files (kresolveddos) are not supported.")
    try:
        rows = [[float(x) for x in line.split()] for line in lines[1:] if line.strip()]
        table = np.array(rows, dtype=float)
    except ValueError as exc:
        raise PostOutputError(f"{path}: unreadable number ({exc}).") from None
    if table.ndim != 2 or table.shape[0] == 0:
        raise PostOutputError(f"{path}: no data rows.")
    return header, table


# ---------------------------------------------------------------------------------------- dos.x
@dataclass(frozen=True, eq=False)
class DosData:
    """dos.x's total DOS. ``dos`` is (nspin, n) in states/eV (spin up, down for nspin = 2)."""

    energies_ev: NDArray[np.float64]
    dos: NDArray[np.float64]
    integrated: NDArray[np.float64]  # states below E (both spins)
    fermi_ev: float | None
    fermi_down_ev: float | None = None  # with two Fermi energies (fixed magnetization)

    @property
    def nspin(self) -> int:
        return int(self.dos.shape[0])

    @property
    def total(self) -> NDArray[np.float64]:
        return np.asarray(self.dos.sum(axis=0))


_EFERMI = re.compile(r"EFermi\s*=\s*([-\d.]+)(?:\s+([-\d.]+))?\s*eV")


def read_dos(path: str | Path) -> DosData:
    """Read dos.x's output file (``fildos``)."""
    path = Path(path)
    header, table = _rows(path)
    names = header.lstrip("#").split()
    nspin = 2 if "dosup(E)" in names else 1
    if table.shape[1] != 2 + nspin:
        raise PostOutputError(
            f"{path}: {table.shape[1]} columns, expected {2 + nspin} for the header {header!r}."
        )
    match = _EFERMI.search(header)
    fermi = float(match.group(1)) if match else None
    fermi_down = float(match.group(2)) if match and match.group(2) else None
    return DosData(
        energies_ev=table[:, 0].copy(),
        dos=table[:, 1 : 1 + nspin].T.copy(),
        integrated=table[:, -1].copy(),
        fermi_ev=fermi,
        fermi_down_ev=fermi_down,
    )


# ----------------------------------------------------------------------------------- projwfc.x
@dataclass(frozen=True, eq=False)
class PdosChannel:
    """One ``pdos_atm#…_wfc#…`` file: an atomic wavefunction of one atom. ``ldos`` is the sum
    over m, (nspin, n) in states/eV; ``j`` is set with spin-orbit coupling."""

    atom: int  # 1-based, as pw.x numbers atoms
    kind: str
    element: str
    wfc: int  # the wavefunction's number in the pseudopotential
    l: str  # noqa: E741  (s, p, d or f, as in the file name)
    ldos: NDArray[np.float64]
    j: float | None = None

    @property
    def orbital(self) -> str:
        """``s``, ``p``, …, or ``p1/2``-style with spin-orbit coupling."""
        if self.j is None:
            return self.l
        half = round(self.j * 2)
        return f"{self.l}{half}/2"


@dataclass(frozen=True, eq=False)
class PdosData:
    """projwfc.x's projected DOS: the total DOS and its projection (``pdos_tot``, (nspin, n))
    and one channel per atomic wavefunction."""

    energies_ev: NDArray[np.float64]
    dos: NDArray[np.float64]
    pdos: NDArray[np.float64]
    channels: tuple[PdosChannel, ...]

    @property
    def nspin(self) -> int:
        return int(self.dos.shape[0])

    def _sum(self, key: str, channels: Iterable[PdosChannel]) -> dict[str, NDArray[np.float64]]:
        out: dict[str, NDArray[np.float64]] = {}
        for c in channels:
            label = {
                "element": c.element,
                "site": f"{c.element}{c.atom}",
                "orbital": c.orbital,
            }[key]
            out[label] = out.get(label, 0) + c.ldos
        return out

    def by_element(self) -> dict[str, NDArray[np.float64]]:
        """Element → PDOS (nspin, n), in order of first appearance."""
        return self._sum("element", self.channels)

    def by_site(self) -> dict[str, NDArray[np.float64]]:
        """``Fe1``, ``O2``, … (element and 1-based atom number) → PDOS (nspin, n)."""
        return self._sum("site", self.channels)

    def by_orbital(
        self, element: str | None = None, atom: int | None = None
    ) -> dict[str, NDArray[np.float64]]:
        """``s``, ``p``, ``d``, … → PDOS (nspin, n), of one element or atom if given. Semicore
        and valence wavefunctions of the same l add up."""
        chosen = [
            c
            for c in self.channels
            if (element is None or c.element == element) and (atom is None or c.atom == atom)
        ]
        return self._sum("orbital", chosen)


#: ``pwgui.pdos_atm#12(Fe1)_wfc#3(d)``, or ``(d_j2.5)`` with spin-orbit coupling
_PDOS_FILE = re.compile(
    r"\.pdos_atm#(?P<atom>\d+)\((?P<kind>[^)]+)\)_wfc#(?P<wfc>\d+)\((?P<l>[spdf])(?:_j(?P<j>[\d.]+))?\)$"
)


def read_pdos(
    directory: str | Path,
    prefix: str | None = None,
    elements: Mapping[str, str] | None = None,
) -> PdosData:
    """Read projwfc.x's files in ``directory`` (``<prefix>.pdos_tot`` and every
    ``<prefix>.pdos_atm#…`` file). ``prefix`` (``filpdos``) is found when there is one
    ``.pdos_tot`` file. ``elements`` maps species labels to elements; by default the element is
    read from the label (``Fe1`` → Fe)."""
    from pwgui.core.structure.model import element_of_kind

    directory = Path(directory)
    if prefix is None:
        totals = sorted(directory.glob("*.pdos_tot"))
        if len(totals) != 1:
            raise PostOutputError(
                f"{directory}: {'no' if not totals else 'more than one'} projwfc.x .pdos_tot "
                "file; name the prefix (filpdos)."
            )
        prefix = totals[0].name.removesuffix(".pdos_tot")
    header, table = _rows(directory / f"{prefix}.pdos_tot")
    names = header.lstrip("#").split()
    nspin = 2 if "dosup(E)" in names else 1
    if table.shape[1] != 1 + 2 * nspin:
        raise PostOutputError(f"{directory}/{prefix}.pdos_tot: unexpected columns {header!r}.")
    energies = table[:, 0].copy()
    channels: list[PdosChannel] = []
    for path in directory.glob(f"{_glob_escape(prefix)}.pdos_atm#*"):
        match = _PDOS_FILE.search(path.name)
        if match is None or not path.name.startswith(prefix + ".pdos_atm#"):
            continue
        _, rows = _rows(path)
        if rows.shape[0] != energies.size or not np.allclose(rows[:, 0], energies):
            raise PostOutputError(f"{path}: its energies differ from {prefix}.pdos_tot.")
        kind = match["kind"]
        element = (elements or {}).get(kind) or element_of_kind(kind)
        if element is None:
            raise PostOutputError(f"{path}: cannot tell the element of species {kind!r}.")
        channels.append(
            PdosChannel(
                atom=int(match["atom"]),
                kind=kind,
                element=element,
                wfc=int(match["wfc"]),
                l=match["l"],
                ldos=rows[:, 1 : 1 + nspin].T.copy(),
                j=float(match["j"]) if match["j"] else None,
            )
        )
    if not channels:
        raise PostOutputError(f"{directory}: no {prefix}.pdos_atm#… files from projwfc.x.")
    channels.sort(key=lambda c: (c.atom, c.wfc, c.j or 0.0))
    return PdosData(
        energies_ev=energies,
        dos=table[:, 1 : 1 + nspin].T.copy(),
        pdos=table[:, 1 + nspin : 1 + 2 * nspin].T.copy(),
        channels=tuple(channels),
    )


def _glob_escape(text: str) -> str:
    return re.sub(r"([*?\[])", r"[\1]", text)


@dataclass(frozen=True)
class AtomCharge:
    """Löwdin charges of one atom: total and per l (``s``, ``p``, …); with spin, also per
    channel and the polarization (up − down)."""

    atom: int
    total: float
    by_l: Mapping[str, float]
    up: Mapping[str, float] | None = None  # "total" and per l
    down: Mapping[str, float] | None = None
    polarization: Mapping[str, float] | None = None


@dataclass(frozen=True)
class ProjwfcOutput:
    """What projwfc.x's standard output says: Löwdin charges and the spilling parameter."""

    charges: tuple[AtomCharge, ...]
    spilling: float | None


_ATOM = re.compile(r"^\s*Atom #\s*(\d+): total charge =\s*([-\d.]+),\s*(.*)$")
_SPIN = re.compile(r"^\s*(spin up|spin down|polarization)\s*=\s*([-\d.]+),\s*(.*)$")
_L_VALUE = re.compile(r"\b([spdf]) =\s*([-\d.]+)")
_SPILLING = re.compile(r"Spilling Parameter:\s*([-\d.]+)")


def read_projwfc_out(path: str | Path) -> ProjwfcOutput:
    """Löwdin charges and spilling from projwfc.x's output (``print_lowdin`` formats)."""
    path = Path(path)
    try:
        text = path.read_text(errors="replace")
    except OSError as exc:
        raise PostOutputError(f"{path}: cannot read it ({exc.strerror or exc}).") from None
    start = text.rfind("Lowdin Charges:")
    if start < 0:
        raise PostOutputError(f"{path}: no 'Lowdin Charges:' block; did projwfc.x finish?")
    atoms: dict[int, dict[str, dict[str, float]]] = {}
    current: int | None = None
    spilling = None
    for line in text[start:].splitlines()[1:]:
        if m := _ATOM.match(line):
            current = int(m[1])
            entry = atoms.setdefault(current, {"total": {}})
            entry["total"]["total"] = float(m[2])
            entry["total"].update({k: float(v) for k, v in _L_VALUE.findall(m[3])})
        elif (m := _SPIN.match(line)) and current is not None:
            key = m[1].replace("spin ", "")
            channel = atoms[current].setdefault(key, {})
            channel["total"] = float(m[2])
            channel.update({k: float(v) for k, v in _L_VALUE.findall(m[3])})
        elif m := _SPILLING.search(line):
            spilling = float(m[1])
            break
    charges = []
    for atom, entry in sorted(atoms.items()):
        total = entry["total"]
        charges.append(
            AtomCharge(
                atom=atom,
                total=total["total"],
                by_l={k: v for k, v in total.items() if k != "total"},
                up=entry.get("up"),
                down=entry.get("down"),
                polarization=entry.get("polarization"),
            )
        )
    return ProjwfcOutput(tuple(charges), spilling)


# --------------------------------------------------------------------------------------- cubes
@dataclass(frozen=True, eq=False)
class VolumeData:
    """Values on a periodic grid: ``values[i, j, k]`` at ``origin + i/n1 a1 + j/n2 a2 +
    k/n3 a3``. ``cell`` rows are the lattice vectors a1, a2, a3 (Å); atoms in Å."""

    values: NDArray[np.float64]
    cell: NDArray[np.float64]
    origin: NDArray[np.float64]
    numbers: NDArray[np.int64]
    positions: NDArray[np.float64]
    quantity: Quantity = "unknown"
    unit: str = ""
    comment: str = ""

    @property
    def shape(self) -> tuple[int, int, int]:
        n1, n2, n3 = self.values.shape
        return int(n1), int(n2), int(n3)

    @property
    def volume_ang3(self) -> float:
        return float(abs(np.linalg.det(self.cell)))

    def integral(self) -> float:
        """∫ values dV over the cell (e.g. the number of electrons of a density)."""
        return float(self.values.mean() * self.volume_ang3)


def read_cube(path: str | Path, quantity: Quantity = "unknown") -> VolumeData:
    """Read a Gaussian cube file. pp.x writes bohr and Rydberg atomic units: positions become
    Å; a ``density`` or ``spin_density`` becomes per Å³ and a ``potential`` (Ry) eV."""
    path = Path(path)
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        raise PostOutputError(f"{path}: cannot read it ({exc.strerror or exc}).") from None
    try:
        head = [line.split() for line in lines[2:6]]
        natoms = int(head[0][0])
        origin = np.array([float(x) for x in head[0][1:4]])
        counts = [int(h[0]) for h in head[1:4]]
        voxels = np.array([[float(x) for x in h[1:4]] for h in head[1:4]])
        atom_lines = [line.split() for line in lines[6 : 6 + abs(natoms)]]
        numbers = np.array([int(a[0]) for a in atom_lines], dtype=np.int64)
        positions = np.array([[float(x) for x in a[2:5]] for a in atom_lines], float)
        data_start = 6 + abs(natoms) + (1 if natoms < 0 else 0)  # MO cubes list orbitals
        # ypp ends its cubes with comments
        numeric = (line for line in lines[data_start:] if not line.lstrip().startswith("#"))
        flat = np.array(" ".join(numeric).split(), dtype=float)
    except (IndexError, ValueError) as exc:
        raise PostOutputError(f"{path}: not a cube file ({exc}).") from None
    angstrom = any(n < 0 for n in counts)  # a negative count means Å
    counts = [abs(n) for n in counts]
    if flat.size != counts[0] * counts[1] * counts[2]:
        raise PostOutputError(
            f"{path}: {flat.size} values for a {counts[0]}×{counts[1]}×{counts[2]} grid."
        )
    scale = 1.0 if angstrom else BOHR_ANG
    values = flat.reshape(counts)  # the last index (z) runs fastest
    if quantity in ("density", "spin_density") and not angstrom:
        values = values / BOHR_ANG**3
    elif quantity == "potential":
        values = values * RY_EV
    return VolumeData(
        values=values,
        cell=voxels * np.array(counts)[:, None] * scale,
        origin=origin * scale,
        numbers=numbers,
        positions=positions.reshape(-1, 3) * scale,
        quantity=quantity,
        unit=QUANTITY_UNITS[quantity],
        comment=lines[0].strip() if lines else "",
    )


def cube_quantity(plot_num: int | None) -> Quantity:
    return PLOT_QUANTITIES.get(plot_num if plot_num is not None else -1, "unknown")


__all__ = [
    "PLOT_QUANTITIES",
    "QUANTITY_UNITS",
    "AtomCharge",
    "DosData",
    "PdosChannel",
    "PdosData",
    "PostOutputError",
    "ProjwfcOutput",
    "Quantity",
    "VolumeData",
    "cube_quantity",
    "read_cube",
    "read_dos",
    "read_pdos",
    "read_projwfc_out",
]
