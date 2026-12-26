# SPDX-License-Identifier: GPL-3.0-or-later
"""Lattice thermal conductivity with phono3py (M9 WP2).

The study ``phono3py`` runs pw.x on supercells in which every atom is moved by the same distance in
a random direction. symfc fits the harmonic and third-order force constants to all forces at once;
phono3py turns them into phonon lifetimes and the conductivity.

Random displacements instead of phono3py's pairs of displaced atoms: silicon (54 atoms) takes 16
runs instead of 181, and noise of 1e-4 eV/Å in the forces, as DFT has, changes the conductivity by
2 % instead of a factor of two (docs/implementation/M9.md).

The force constants and the conductivities are stored under ``phono3py/`` in the study's directory,
keyed by the forces they come from. phono3py is an optional extra, imported here only. Its exact
solver keeps Python's lock for seconds: :func:`load_apart` computes in a process of its own.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import json
import logging
import os
import sys
import tempfile
import warnings
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.kpoints import mesh_from_spacing
from pwgui.core.qe.options import CalcOptions, StudyKind
from pwgui.core.qe.phonon import is_metal
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.structure import build
from pwgui.core.structure._program import run as run_program
from pwgui.core.structure.model import Structure
from pwgui.core.workflow import displacements
from pwgui.core.workflow.displacements import MAX_DISPLACEMENT, MAX_RESIDUAL_FORCE, NARROW
from pwgui.core.workflow.model import Step, Study, Workflow
from pwgui.core.workflow.variants import (
    RANDOM_CONV_THR_RY,
    VariantOptions,
    random_displacements,
)
from pwgui.errors import StructureError, WorkflowError

log = logging.getLogger(__name__)
KIND: StudyKind = "phono3py"
STORE = "phono3py"
STORE_FORMAT = 1
Method = Literal["rta", "exact"]
#: q-points of the default mesh: spacing in Å⁻¹ with 2π (19×19×19 for silicon)
QSPACING = 0.11
#: of the coarser mesh that the result is compared with
COARSE = 2 / 3
#: part of the conductivity that the mesh may miss before a note says so (``endless_mesh``)
MESH_TOLERANCE = 0.1
TEMPERATURES = tuple(float(t) for t in range(100, 1001, 50))
#: a mode below this (THz) is imaginary, not numerical noise of an acoustic mode at Γ
IMAGINARY_THZ = -0.1
#: seconds a computation in a process of its own may take
TIME_LIMIT_S = 6 * 3600


@dataclass(frozen=True)
class ConductivitySettings:
    """How the conductivity is computed from the force constants."""

    #: q-points; None: from ``QSPACING``
    mesh: tuple[int, int, int] | None = None
    #: relaxation-time approximation, or the exact solution of the linearized Boltzmann equation
    method: Method = "rta"
    isotopes: bool = True  # scattering by the natural mixture of isotopes

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConductivitySettings:
        mesh = data.get("mesh")
        return cls(
            None if mesh is None else (int(mesh[0]), int(mesh[1]), int(mesh[2])),
            data.get("method", "rta"),
            bool(data.get("isotopes", True)),
        )


@dataclass(frozen=True, eq=False)
class Conductivity:
    """The tensor (W/(m·K); xx, yy, zz, yz, xz, xy) at each temperature on one mesh, and what each
    mode adds to its average, with the mode's mean free path (Å, relaxation-time approximation)."""

    mesh: tuple[int, int, int]
    temperatures: NDArray[np.float64]
    tensor: NDArray[np.float64]  # (T, 6)
    paths: NDArray[np.float64]  # (T, modes)
    shares: NDArray[np.float64]  # (T, modes), their sum is the average
    lowest_thz: float

    @property
    def average(self) -> NDArray[np.float64]:
        return np.asarray(self.tensor[:, :3].mean(axis=1))

    def at(self, temperature: float) -> int:
        return int(np.argmin(np.abs(self.temperatures - temperature)))

    def cumulative(self, i: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Mean free paths (nm, rising) and the conductivity of the modes up to each, at the
        ``i``-th temperature: what grains or a film of that size leave."""
        used = self.shares[i] > 0
        order = np.argsort(self.paths[i][used])
        return self.paths[i][used][order] / 10, np.cumsum(self.shares[i][used][order])


@dataclass(frozen=True, eq=False)
class ConductivityData:
    """A study's result; ``result`` is None until every run is done, or when ``error`` says why."""

    name: str
    state: str
    base: Structure
    supercell: tuple[int, int, int]
    runs: int
    displacement: float
    settings: ConductivitySettings
    result: Conductivity | None = None
    coarse: Conductivity | None = None
    error: str = ""
    notes: tuple[str, ...] = field(default=())


def _phono3py() -> Any:
    try:
        import phono3py
        import symfc  # noqa: F401  (fits the force constants)
    except ImportError:
        raise WorkflowError(
            "The lattice thermal conductivity needs phono3py and symfc. Install them in PWGui's "
            "environment: conda install -c conda-forge phono3py symfc (or pip install)."
        ) from None
    return phono3py


def _model(structure: Structure, repeats: tuple[int, int, int]) -> Any:
    phono3py = _phono3py()
    from ase.data import atomic_masses
    from phonopy.structure.atoms import PhonopyAtoms

    if len(set(structure.kinds)) > len(set(structure.symbols)):
        raise WorkflowError(
            "The lattice thermal conductivity cannot keep species of one element apart (as Fe1 "
            "and Fe2 of an antiferromagnet): phono3py would use too much symmetry."
        )
    unit = PhonopyAtoms(
        symbols=list(structure.symbols),
        cell=structure.cell,
        scaled_positions=structure.scaled_positions,
        masses=[float(atomic_masses[z]) for z in structure.numbers],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return phono3py.Phono3py(
            unit, supercell_matrix=np.diag(repeats), primitive_matrix=np.eye(3), log_level=0
        )


@lru_cache(maxsize=32)  # takes seconds, and a setup dialog plans at every change
def runs_needed(structure: Structure, repeats: tuple[int, int, int]) -> int:
    """phono3py's estimate of the random supercells that determine the third-order constants."""
    model = _model(structure, repeats)
    model.generate_displacements(number_of_snapshots="auto", distance=0.03, random_seed=1)
    return len(model.displacements)


def plan(calc: PwCalculation, options: CalcOptions, label: str) -> Workflow:
    """The root, then the supercells with random displacements."""
    scan = options.scan
    repeats = displacements._start(calc, options)
    if not all(calc.structure.pbc):
        raise WorkflowError(
            "The lattice thermal conductivity needs a crystal, periodic in all directions."
        )
    distance = scan.conductivity_displacement
    if not 0 < distance <= MAX_DISPLACEMENT:
        raise WorkflowError(
            f"The displacement must be between 0 and {MAX_DISPLACEMENT} Å (0.03 is usual), not "
            f"{distance:g}."
        )
    count = scan.conductivity_runs
    needed = runs_needed(calc.structure, repeats)
    if count is None:
        count = needed
    if count < 1:
        raise WorkflowError("The number of supercells must be at least 1.")
    names = [f"rand_{i:03d}" for i in range(1, count + 1)]
    steps = [Step(displacements.ROOT, "pw")]
    for seed, name in enumerate(names, start=1):
        move = VariantOptions(supercell=repeats, random_distance=distance, random_seed=seed)
        steps.append(Step(name, "variant", displacements.ROOT, move.to_dict()))
    record = {
        "precision": options.precision,
        "supercell": list(repeats),
        "displacement": distance,
        "needed": needed,
        "points": names,
    }
    root = displacements._tight(calc, RANDOM_CONV_THR_RY)
    return Workflow(f"Thermal conductivity: {label}", root, tuple(steps), Study(KIND, record))


# ---------------------------------------------------------------------- the force constants
def _forces(
    runs: displacements.Runs, base: Structure, residual: Any, names: list[str]
) -> tuple[Any, NDArray[np.float64], NDArray[np.float64]]:
    """phono3py's model, and the displacements and forces of the runs in its order of atoms."""
    model = _model(base, runs.repeats)
    order = displacements._order(model, build.supercell(base, runs.repeats))
    unit_atom = {int(s): u for u, s in enumerate(model.supercell.u2s_map)}
    of_unit = np.array([unit_atom[int(s)] for s in model.supercell.s2u_map])
    left = np.zeros((base.nat, 3)) if residual is None else np.asarray(residual, float)
    moves, forces = [], []
    for name in names:
        options = VariantOptions.from_dict(runs.workflow.step(name).options)
        assert options.random_distance is not None
        assert options.random_seed is not None
        found = runs.read(name).forces_ev_ang
        if found is None:
            raise WorkflowError(f"Run {name} has no forces.")
        moved = random_displacements(len(order), options.random_distance, options.random_seed)
        moves.append(moved[order])
        forces.append(np.asarray(found, float)[order] - left[of_unit])
    return model, np.array(moves), np.array(forces)


def _fit(model: Any, moves: Any, forces: Any, store: Path, mark: str) -> None:
    """Give ``model`` its force constants: the stored ones, or symfc's fit."""
    path = store / f"fc-{mark}.npz"
    kept = _read(path)
    if kept is not None:
        model.fc2, model.fc3 = kept["fc2"], kept["fc3"]
        return
    model.displacements = moves
    model.forces = forces
    model.produce_fc3(fc_calculator="symfc")
    if model.fc2 is None:
        model.produce_fc2(fc_calculator="symfc")
    _write(path, {"fc2": model.fc2, "fc3": model.fc3})


def _write(path: Path, arrays: Mapping[str, Any]) -> None:
    """A directory that cannot be written to only costs the computation again."""
    tmp = path.with_suffix(".tmp")
    try:
        path.parent.mkdir(exist_ok=True)
        with open(tmp, "wb") as out:
            np.savez_compressed(out, format=STORE_FORMAT, **arrays)
        tmp.replace(path)
    except OSError as exc:
        log.warning("Results of phono3py cannot be stored: %s", exc)


def _read(path: Path) -> dict[str, Any] | None:
    try:
        with np.load(path, allow_pickle=False) as data:
            if int(data["format"]) != STORE_FORMAT:
                return None
            return {name: data[name] for name in data.files}
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None  # none yet, or damaged: compute it


# ---------------------------------------------------------------------- the conductivity
def conductivity(
    model: Any, mesh: tuple[int, int, int], method: Method = "rta", isotopes: bool = True
) -> Conductivity:
    """The conductivity on ``mesh`` from the force constants of ``model``."""
    model.mesh_numbers = list(mesh)
    # the acoustic modes at Γ do not move, but their coupling would be enormous
    model.init_phph_interaction(exclude_gamma_acoustic=True)
    model.run_thermal_conductivity(temperatures=list(TEMPERATURES), is_isotope=isotopes)
    found = model.thermal_conductivity
    n_t = len(TEMPERATURES)
    points = float(np.prod(found.mesh_numbers))
    tensor = np.asarray(found.kappa, float).reshape(n_t, 6)
    shares = np.asarray(found.mode_kappa, float)[0][..., :3].mean(axis=-1) / points
    width = np.asarray(found.gamma, float)[0]
    if isotopes:
        width = width + np.asarray(found.gamma_isotope, float)[0][None]
    speed = np.linalg.norm(np.asarray(found.group_velocities, float), axis=-1)  # Å THz
    with np.errstate(divide="ignore", invalid="ignore"):
        paths = np.where(width > 0, speed[None] / (4 * np.pi * width), 0.0)  # τ = 1 / 4πΓ
    lowest = float(np.min(found.frequencies))
    if method == "exact":
        model.run_thermal_conductivity(
            temperatures=list(TEMPERATURES), is_isotope=isotopes, is_LBTE=True
        )
        tensor = np.asarray(model.thermal_conductivity.kappa, float).reshape(n_t, 6)
    return Conductivity(
        (int(mesh[0]), int(mesh[1]), int(mesh[2])),
        np.array(TEMPERATURES),
        tensor,
        paths.reshape(n_t, -1),
        shares.reshape(n_t, -1),
        lowest,
    )


def default_mesh(structure: Structure) -> tuple[int, int, int]:
    return mesh_from_spacing(structure.cell, QSPACING, structure.pbc)


def coarse_mesh(mesh: tuple[int, int, int]) -> tuple[int, int, int]:
    a, b, c = (max(1, round(n * COARSE)) for n in mesh)
    return a, b, c


def endless_mesh(
    fine: float, mesh: tuple[int, int, int], rough: float, coarse: tuple[int, int, int]
) -> float:
    """The conductivity on an endlessly dense mesh, from two meshes: what a mesh of n points along
    each direction misses goes as 1/n."""
    n, m = float(np.prod(mesh)) ** (1 / 3), float(np.prod(coarse)) ** (1 / 3)
    return fine if n <= m else fine + (fine - rough) * m / (n - m)


def _stored(
    store: Path, mark: str, mesh: tuple[int, int, int], method: Method, isotopes: bool
) -> tuple[Path, Conductivity | None]:
    text = "x".join(map(str, mesh)) + f"-{method}" + ("" if isotopes else "-pure")
    path = store / f"kappa-{mark}-{text}.npz"
    kept = _read(path)
    if kept is None:
        return path, None
    return path, Conductivity(
        mesh, kept["temperatures"], kept["tensor"], kept["paths"], kept["shares"],
        float(kept["lowest"]),
    )  # fmt: skip


def _mark(moves: NDArray[np.float64], forces: NDArray[np.float64], base: Structure) -> str:
    digest = hashlib.md5(base.id.encode())
    for array in (moves, forces):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()[:16]


def load(workdir: str | Path, settings: ConductivitySettings | None = None) -> ConductivityData:
    """The conductivity of the study in ``workdir``: stored, or computed (seconds to minutes)."""
    data = _load(Path(workdir), settings or ConductivitySettings(), compute=True)
    assert data is not None
    return data


def load_apart(
    workdir: str | Path,
    settings: ConductivitySettings | None = None,
    stopped: Callable[[], bool] = lambda: False,
) -> ConductivityData:
    """As :func:`load`, but what is not stored is computed in a process of its own, which leaves
    this one (a GUI) free. ``stopped`` ends it."""
    workdir, settings = Path(workdir), settings or ConductivitySettings()
    if (data := _load(workdir, settings, compute=False)) is not None:
        return data
    command = [
        *(sys.executable, "-m", "pwgui.core.workflow.conductivity"),
        *(str(workdir.resolve()), json.dumps(settings.to_dict())),
    ]
    threads = max(1, (os.cpu_count() or 2) // 2)
    with tempfile.TemporaryDirectory(prefix="pwgui-phono3py-") as scratch:
        try:
            _, output = run_program(
                command, Path(scratch), threads=threads, timeout_s=TIME_LIMIT_S, cancelled=stopped
            )
        except StructureError as exc:
            raise WorkflowError(str(exc)) from None
    data = _load(workdir, settings, compute=False)
    if data is None:
        lines = [line for line in output.splitlines() if line.strip()]
        raise WorkflowError(f"phono3py failed: {lines[-1] if lines else 'no message'}")
    return data


def _load(workdir: Path, settings: ConductivitySettings, compute: bool) -> ConductivityData | None:
    """None when something must be computed and ``compute`` is False."""
    if settings.mesh is not None and min(settings.mesh) < 1:
        raise WorkflowError(f"A q-mesh needs three numbers of at least 1, not {settings.mesh}.")
    runs = displacements.Runs(workdir, KIND, "lattice thermal conductivity")
    names = [str(n) for n in runs.options.get("points") or []]
    root = runs.workflow.root_step.name
    state, waiting = runs.waiting([root, *names])
    data = ConductivityData(
        runs.workflow.name,
        state,
        runs.workflow.root.structure,
        runs.repeats,
        len(names),
        float(runs.options["displacement"]),
        settings,
        error=waiting,
    )
    if waiting:
        return data
    base, results = runs.at_rest(root)
    residual = results.forces_ev_ang
    model, moves, forces = _forces(runs, base, residual, names)
    mark = _mark(moves, forces, base)
    mesh = settings.mesh or default_mesh(base)
    store = workdir / STORE
    fitted = False
    found: list[Conductivity] = []
    # the coarser mesh only tests convergence: the approximation is enough for it
    for numbers, method in ((mesh, settings.method), (coarse_mesh(mesh), "rta")):
        path, kept = _stored(store, mark, numbers, method, settings.isotopes)
        if kept is None:
            if not compute:
                return None
            if not fitted:
                _fit(model, moves, forces, store, mark)
                fitted = True
            kept = conductivity(model, numbers, method, settings.isotopes)
            _write(
                path,
                {
                    "temperatures": kept.temperatures,
                    "tensor": kept.tensor,
                    "paths": kept.paths,
                    "shares": kept.shares,
                    "lowest": kept.lowest_thz,
                },
            )
        found.append(kept)
    notes = _notes(runs, base, residual, found[0], found[1])
    error = ""
    if found[0].lowest_thz < IMAGINARY_THZ:
        error = (
            f"The crystal has imaginary phonons ({found[0].lowest_thz:.2f} THz): it is not at a "
            "minimum, or the supercell is too small. There is no conductivity."
        )
    return dataclasses.replace(
        data,
        base=base,
        result=None if error else found[0],
        coarse=found[1],
        error=error,
        notes=tuple(notes),
    )


def _notes(
    runs: displacements.Runs,
    base: Structure,
    residual: Any,
    result: Conductivity,
    coarse: Conductivity,
) -> list[str]:
    notes = []
    i = result.at(300)
    # both in the relaxation-time approximation: the shares are, whatever the method
    fine, rough = float(result.shares[i].sum()), float(coarse.shares[i].sum())
    limit = endless_mesh(fine, result.mesh, rough, coarse.mesh)
    if fine > 0 and abs(limit / fine - 1) > MESH_TOLERANCE:
        guess = f", which points to about {limit:.3g} on an endless one" if limit > 0 else ""
        notes.append(
            f"The conductivity at 300 K still depends on the mesh: {rough:.3g} W/(m·K) on "
            f"{'×'.join(map(str, coarse.mesh))} q-points, {fine:.3g} on "
            f"{'×'.join(map(str, result.mesh))}{guess}. Use a denser mesh."
        )
    needed = int(runs.options.get("needed", 0))
    count = len(runs.options.get("points") or [])
    if count < needed:
        notes.append(
            f"{count} supercells are fewer than the {needed} that the force constants need: the "
            "conductivity can be far off."
        )
    if residual is not None:
        largest = float(np.max(np.linalg.norm(np.asarray(residual, float), axis=1)))
        if largest > MAX_RESIDUAL_FORCE:
            notes.append(
                f"The crystal is not at a minimum: forces up to {largest:.3f} eV/Å act on its "
                "atoms. Relax it first (Start from: a relaxation)."
            )
    width = float(np.min(np.array(runs.repeats) * displacements._widths(base)))
    if width < NARROW:
        notes.append(f"The supercell is only {width:.1f} Å wide: use more repeats.")
    if is_metal(runs.workflow.root):
        notes.append("This is the lattice's share only: in a metal, electrons carry most heat.")
    elif len(set(base.numbers.tolist())) > 1:
        notes.append("No LO-TO splitting: a polar crystal's highest optical modes are too low.")
    return notes


def conductivity_csv(result: Conductivity) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["T_K", "average_W_mK", "xx", "yy", "zz", "yz", "xz", "xy"])
    for t, mean, row in zip(result.temperatures, result.average, result.tensor, strict=True):
        writer.writerow([f"{x:.6g}" for x in (t, mean, *row)])
    return out.getvalue()


def main(argv: list[str]) -> int:
    """The process of :func:`load_apart`: compute and store."""
    try:
        data = load(argv[0], ConductivitySettings.from_dict(json.loads(argv[1])))
    except WorkflowError as exc:
        print(exc, file=sys.stderr)
        return 1
    if data.error:
        print(data.error, file=sys.stderr)
    return 0


__all__ = [
    "KIND",
    "Conductivity",
    "ConductivityData",
    "ConductivitySettings",
    "coarse_mesh",
    "conductivity",
    "conductivity_csv",
    "default_mesh",
    "load",
    "load_apart",
    "plan",
    "runs_needed",
]

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
