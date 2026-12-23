# SPDX-License-Identifier: GPL-3.0-or-later
"""Grand potentials and phase diagrams (M5 WP6a; Reuter and Scheffler, PRB 65, 035406).

Ω_φ = [G_φ(T) − Σ_i N_i μ_i(T, p_i)] / norm_φ. Everything here is a pure function of a
:class:`~pwgui.core.thermo.phases.System`; crossings and boundaries are solved on the lines
(bisection), not read off the grid. Energies in eV; μ_i is per atom.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.validate import Issue
from pwgui.core.thermo.gases import P0_BAR, GasRangeError, gas
from pwgui.core.thermo.phases import Phase, ReservoirSpec, System, ThermoError
from pwgui.units import K_BOLTZMANN_EV

EV_ANG2_TO_JM2 = 16.02176634  # eV/Å² → J/m²
#: a limit phase (bulk) makes the diagram invalid where its grand potential is below -tol (eV)
WINDOW_TOL_EV = 1e-9

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]
Env = Mapping[str, Array]


def variables(system: System) -> list[str]:
    """Names of every variable the spec can put on an axis."""
    out = ["T"]
    for r in system.spec.reservoirs:
        if r.kind == "gas":
            out.append(f"p.{r.species}")
        elif r.kind == "free":
            out.append(f"dmu.{r.species}")
    return out


def mu_atom(system: System, r: ReservoirSpec, env: Env, _above: tuple[str, ...] = ()) -> Array:
    """Chemical potential per atom of reservoir ``r`` (eV, absolute, the DFT energy scale).

    A gas of several elements fixes only a sum: μ_O = μ(H₂O) − 2 μ_H, so the other elements need
    reservoirs of their own that do not lead back to this one."""
    if r.species in _above:
        raise ThermoError(
            f"The reservoirs of {' and '.join(dict.fromkeys(_above))} define each other; take one "
            "of them from its element.",
            "thermo.gas_elements",
        )
    ref = system.references.get(r.species)
    if ref is None:
        raise ThermoError(
            f"The {r.species} reservoir has no finished reference run.", "thermo.missing_reference"
        )
    t = env["T"]
    if r.kind == "gas":
        if r.gas is None:
            raise ThermoError(f"The {r.species} gas reservoir names no gas.", "thermo.no_gas")
        g = gas(r.gas)
        n = g.elements.get(r.species, 0)
        if n == 0:
            raise ThermoError(f"{r.gas} contains no {r.species}.", "thermo.reference_mismatch")
        log10_p = env.get(f"p.{r.species}", np.asarray(r.fixed if r.fixed is not None else 0.0))
        mu = (
            ref.energy_ev
            + (ref.zero_point_ev or 0.0)
            + r.shift_ev
            + g.delta_mu_ev(t)
            + K_BOLTZMANN_EV * t * np.log(10.0) * (log10_p + np.log10(1.0 / P0_BAR))
        )
        by_species = {q.species: q for q in system.spec.reservoirs}
        for other, count in g.elements.items():
            if other == r.species:
                continue
            if other not in by_species:
                raise ThermoError(
                    f"{r.gas} sets the chemical potential of {r.species} only together with "
                    f"{other}, which has no reservoir.",
                    "thermo.gas_elements",
                )
            mu = mu - count * mu_atom(system, by_species[other], env, (*_above, r.species))
        return np.asarray(mu / n, float)
    n_ref = ref.composition.get(r.species, 0)
    if n_ref == 0:
        raise ThermoError(
            f"The reference run for {r.species} has no {r.species} atoms.",
            "thermo.reference_mismatch",
        )
    base = (ref.free_energy(t) + r.shift_ev) / n_ref
    if r.kind == "free":
        dmu = env.get(f"dmu.{r.species}", np.asarray(r.fixed if r.fixed is not None else 0.0))
        return np.asarray(base + dmu, float)
    return np.asarray(base, float)


def _grand(phase: Phase, system: System, env: Env, norm: float | None) -> Array:
    total: Array = phase.free_energy(env["T"])
    by_species = {r.species: r for r in system.spec.reservoirs}
    for species, n in phase.composition.items():
        r = by_species.get(species)
        if r is None:
            raise ThermoError(
                f"{phase.label} contains {species}, which has no reservoir.",
                "thermo.composition_unreachable",
            )
        total = total - n * mu_atom(system, r, env)
    return total / (phase.norm(system.spec.norm) if norm is None else norm)


def omega(system: System, env: Env) -> Array:
    """Ω of every phase, shape (n_phases, *grid)."""
    arrays = np.broadcast_arrays(*[_grand(p, system, env, None) for p in system.phases])
    return np.stack(arrays)


def window(system: System, env: Env) -> NDArray[np.bool_]:
    """True where no limit phase (a bulk compound) has negative grand potential per cell."""
    shape = np.broadcast(*env.values()).shape
    ok = np.ones(shape, bool)
    for p in system.limits:
        ok &= _grand(p, system, env, 1.0) >= -WINDOW_TOL_EV
    return ok


@dataclass(frozen=True)
class Crossing:
    """Where phase ``below`` (lower side of the axis) gives way to ``above``."""

    value: float  # axis variable at the crossing
    below: str  # phase ids
    above: str
    omega: float  # Ω there


@dataclass(frozen=True)
class Boundary:
    """Points where two phases have equal Ω, on the lines of the grid."""

    phase_a: str
    phase_b: str
    points: Array  # (k, 2): axis 0, axis 1 values


@dataclass(frozen=True)
class Diagram:
    system: System
    axes: tuple[str, ...]
    grids: tuple[Array, ...]  # 1D values of each axis
    omega: Array  # (n_phases, *shape)
    stable: NDArray[np.int64]  # index into system.phases, shape = grid
    window: NDArray[np.bool_]
    crossings: tuple[Crossing, ...] = ()  # one axis
    boundaries: tuple[Boundary, ...] = ()  # two axes

    @property
    def phase_ids(self) -> list[str]:
        return [p.id for p in self.system.phases]

    def stable_labels(self) -> list[str]:
        return [self.system.phases[i].label for i in range(len(self.system.phases))]


def _env(system: System, axes: tuple[str, ...], grids: tuple[Array, ...]) -> dict[str, Array]:
    n = len(grids)
    env: dict[str, Array] = {"T": np.asarray(system.spec.temperature, float)}
    for k, (name, values) in enumerate(zip(axes, grids, strict=True)):
        shp = [1] * n
        shp[k] = len(values)
        env[name] = values.reshape(shp)
    shape = tuple(len(g) for g in grids)
    return {k: np.broadcast_to(v, shape) if v.ndim else v for k, v in env.items()}


def check_ranges(system: System) -> list[Issue]:
    """Issues the spec itself has: axes, gases out of range, and the like."""
    spec = system.spec
    issues: list[Issue] = []
    if not 1 <= len(spec.axes) <= 2:
        issues.append(Issue("error", "thermo.axes", "Choose one or two axes.", "axes"))
    names = [a.variable for a in spec.axes]
    known = variables(system)
    for a in spec.axes:
        if a.variable not in known:
            issues.append(
                Issue("error", "thermo.axis_unknown", f"No variable {a.variable}.", a.variable)
            )
        if a.points < 2 or a.stop <= a.start:
            issues.append(
                Issue("error", "thermo.axis_range", f"{a.variable}: need start < stop.", a.variable)
            )
    if len(set(names)) != len(names):
        issues.append(Issue("error", "thermo.axes", "The two axes must differ.", "axes"))
    t_lo = t_hi = spec.temperature
    for a in spec.axes:
        if a.variable == "T":
            t_lo, t_hi = a.start, a.stop
    for r in spec.reservoirs:
        if r.kind != "gas" or r.gas is None:
            continue
        try:
            gas(r.gas).delta_mu_ev(np.array([t_lo, t_hi]))
        except GasRangeError as exc:
            issues.append(Issue("error", GasRangeError.code, str(exc), f"reservoir.{r.species}"))
        except Exception as exc:  # unknown gas
            issues.append(Issue("error", "thermo.no_gas", str(exc), f"reservoir.{r.species}"))
    return issues


def evaluate(system: System) -> Diagram:
    """The diagram on the grid of the spec's axes. Call :func:`pwgui.core.thermo.compat.check`
    first: it raises on a missing reservoir or a bad range, never extrapolates."""
    issues = [i for i in check_ranges(system) if i.level == "error"]
    if issues:
        raise ThermoError(issues[0].message, issues[0].code)
    if not system.phases:
        raise ThermoError("No phases to compare.", "thermo.no_phases")
    spec = system.spec
    axes = tuple(a.variable for a in spec.axes)
    grids = tuple(np.linspace(a.start, a.stop, a.points) for a in spec.axes)
    env = _env(system, axes, grids)
    om = omega(system, env)
    stable = np.argmin(om, axis=0)
    diagram = Diagram(system, axes, grids, om, stable, window(system, env))
    if len(axes) == 1:
        return _with_crossings(diagram)
    return _with_boundaries(diagram)


def _omega_at(system: System, env: dict[str, Array], a: IntArray, b: IntArray) -> Array:
    """Ω_a − Ω_b at points (``a``, ``b`` are phase indices per point)."""
    om = omega(system, env)
    idx = np.arange(om.shape[1])
    diff: Array = om[a, idx] - om[b, idx]
    return diff


def _bisect(
    system: System, base: dict[str, Array], var: str, lo: Array, hi: Array, a: IntArray, b: IntArray
) -> Array:
    """Solve Ω_a = Ω_b between ``lo`` and ``hi`` along ``var`` (sign change assumed)."""
    lo, hi = lo.copy(), hi.copy()
    f_lo = _omega_at(system, base | {var: lo}, a, b)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f_mid = _omega_at(system, base | {var: mid}, a, b)
        left = np.sign(f_mid) == np.sign(f_lo)
        lo = np.where(left, mid, lo)
        hi = np.where(left, hi, mid)
        f_lo = np.where(left, f_mid, f_lo)
    return 0.5 * (lo + hi)


def _with_crossings(d: Diagram) -> Diagram:
    system, var, x = d.system, d.axes[0], d.grids[0]
    change = np.nonzero(np.diff(d.stable) != 0)[0]
    if change.size == 0:
        return d
    a, b = d.stable[change], d.stable[change + 1]
    base: dict[str, Array] = {"T": np.full(change.size, system.spec.temperature)}
    sol = _bisect(system, base, var, x[change], x[change + 1], a, b)
    at = omega(system, base | {var: sol})
    crossings = tuple(
        Crossing(
            float(v),
            system.phases[int(i)].id,
            system.phases[int(j)].id,
            float(at[int(i), k]),
        )
        for k, (v, i, j) in enumerate(zip(sol, a, b, strict=True))
    )
    return Diagram(d.system, d.axes, d.grids, d.omega, d.stable, d.window, crossings=crossings)


def _with_boundaries(d: Diagram) -> Diagram:
    system = d.system
    found: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for axis in (0, 1):
        other = 1 - axis
        s = np.moveaxis(d.stable, axis, 0)
        i, j = np.nonzero(s[:-1] != s[1:])  # i along the scanned axis, j along the other
        if i.size == 0:
            continue
        a, b = s[i, j], s[i + 1, j]
        x = d.grids[axis]
        fixed = d.grids[other][j]
        base: dict[str, Array] = {
            "T": np.full(i.size, system.spec.temperature),
            d.axes[other]: fixed,
        }
        sol = _bisect(system, base, d.axes[axis], x[i], x[i + 1], a, b)
        for k in range(i.size):
            pair = (int(min(a[k], b[k])), int(max(a[k], b[k])))
            point = (sol[k], fixed[k]) if axis == 0 else (fixed[k], sol[k])
            found.setdefault(pair, []).append((float(point[0]), float(point[1])))
    boundaries = tuple(
        Boundary(system.phases[p].id, system.phases[q].id, np.array(pts))
        for (p, q), pts in sorted(found.items())
    )
    return Diagram(d.system, d.axes, d.grids, d.omega, d.stable, d.window, boundaries=boundaries)
