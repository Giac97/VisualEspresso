# SPDX-License-Identifier: GPL-3.0-or-later
"""Analysis of molecular dynamics (M7 WP3): real pw.x outputs and trajectories with known
answers."""

import csv
import dataclasses
import io
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.cli.main import main
from pwgui.core import md
from pwgui.core.qe.pw_out import MdSettings, PwOutParser, read_pw_out
from pwgui.core.qe.results import read_pw_xml
from pwgui.units import RY_EV

QE = Path(__file__).parents[1] / "data" / "qe"


def trajectory(positions, cell, elements=None, dt=0.001, **settings) -> md.Trajectory:
    positions = np.asarray(positions, dtype=float)
    n, atoms, _ = positions.shape
    cells = np.asarray(cell, dtype=float)
    if cells.ndim == 2:
        cells = np.repeat(cells[None], n, axis=0)
    flat = np.zeros(n)
    return md.Trajectory(
        elements=tuple(elements or ["Al"] * atoms),
        times=np.arange(n) * dt,
        positions=positions,
        cells=cells,
        potential=flat,
        kinetic=flat,
        temperature=flat + 300.0,
        conserved=flat,
        pressure=flat,
        settings=MdSettings(**settings),
    )


# --------------------------------------------------------------------------- pw.x outputs
def test_md_output() -> None:
    p = read_pw_out(QE / "out" / "si-md.out")
    assert p.md == MdSettings(dt_fs=1.0014, thermostat="svr", target_k=600.0, coupling_steps=5.0)
    assert len(p.steps) == 12
    first, last = p.steps[0], p.steps[-1]
    assert first.time_ps == 0.0  # pw.x prints the time of the next geometry
    assert last.time_ps == pytest.approx(11 * 1.0014e-3)
    # the values of a step belong to the geometry of its SCF
    assert first.conserved_ev == pytest.approx(first.energy_ev + first.kinetic_ev, abs=1e-6)
    assert last.conserved_ev == pytest.approx(last.energy_ev + last.kinetic_ev, abs=1e-6)
    assert first.temperature_k == pytest.approx(102.8, abs=0.1)
    assert p.relax is None


def test_vcmd_output() -> None:
    p = read_pw_out(QE / "out" / "si-vcmd.out")
    assert len(p.steps) == 12
    text = (QE / "out" / "si-vcmd.out").read_text()
    printed = [line for line in text.splitlines() if "Ekin =" in line][2].split()
    third = p.steps[2]
    assert third.kinetic_ev == pytest.approx(float(printed[2]) * RY_EV)
    # pw.x's T is a running average: the temperature comes from the kinetic energy
    assert third.temperature_k == pytest.approx(2 * third.kinetic_ev / (3 * 8.617333e-5), rel=1e-5)
    assert abs(third.temperature_k - float(printed[6])) > 5
    t = md.load_trajectory(QE / "out" / "si-vcmd.out")
    assert t.cell_moves
    assert t.step_ps == pytest.approx(0.001, abs=1e-5)


def test_vcmd_stress_in_the_xml_is_repaired() -> None:
    """pw.x multiplies the stress by the cell's volume before it writes the XML."""
    xml, out = QE / "xml" / "si-vcmd.xml", QE / "out" / "si-vcmd.out"
    r = read_pw_xml(xml, pw_out=out)
    assert r.pressure_gpa == pytest.approx(-2.708, abs=1e-3)
    assert np.trace(r.stress_gpa) / 3 == pytest.approx(2.708, abs=1e-3)
    assert r.max_force_ev_ang == pytest.approx(r.steps[-1].max_force_ev_ang, abs=1e-3)
    assert read_pw_xml(xml).stress_gpa is None  # nothing to repair it with
    relaxed = read_pw_xml(QE / "xml" / "si-vcrelax.xml")
    assert relaxed.stress_gpa is not None  # other runs are fine
    stored = r.to_dict()["steps"][-1]
    assert stored["temperature_k"] == pytest.approx(r.steps[-1].temperature_k)


def test_a_running_output_and_other_runs(tmp_path) -> None:
    text = (QE / "out" / "si-md.out").read_text()
    parser = PwOutParser()
    parser.feed(text[: text.index("iteration =     4")])
    assert len(md.trajectory_from(parser.progress)) == 3
    with pytest.raises(md.TrajectoryError, match="no molecular-dynamics"):
        md.load_trajectory(QE / "out" / "si-relax.out")
    with pytest.raises(md.TrajectoryError):
        md.load_trajectory(tmp_path)
    (tmp_path / "pw.out").write_text((QE / "out" / "si-vcmd.out").read_text())
    (tmp_path / "pw.in").write_text(
        "&IONS\n  ion_temperature = 'rescaling'\n  nraise = 5\n  tempw = 6.0d2\n/\n"
    )
    settings = md.load_trajectory(tmp_path).settings  # vc-md prints none of this
    assert settings == MdSettings(None, "rescaling", 600.0, 5.0)


# --------------------------------------------------------------------------- g(r)
def test_neighbours_of_a_crystal() -> None:
    a = 4.05
    primitive = bulk("Al", "fcc", a=a)  # skewed, one atom: only images as neighbours
    t = trajectory(np.repeat(primitive.positions[None], 3, 0), primitive.cell)
    g = md.pair_distribution(t, rmax=5.5, width=0.05)
    for r, neighbours in ((3.5, 12), (4.5, 18), (5.3, 42)):
        assert g.coordination[np.searchsorted(g.r, r)] == pytest.approx(neighbours)
    assert g.first_peak[0] == pytest.approx(a / np.sqrt(2), abs=0.05)
    cubic = bulk("Al", "fcc", a=a, cubic=True) * (2, 2, 2)
    big = trajectory(np.repeat(cubic.positions[None], 2, 0), cubic.cell)
    assert np.allclose(md.pair_distribution(big, rmax=5.5).g, g.g, atol=1e-6)
    assert md.half_width(big.cells) == pytest.approx(a)


def test_partial_distributions() -> None:
    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    symbols = atoms.get_chemical_symbols()
    t = trajectory(np.repeat(atoms.positions[None], 2, 0), atoms.cell, symbols)
    assert md.pairs(t) == [("Na", "Na"), ("Na", "Cl"), ("Cl", "Cl")]
    unlike = md.pair_distribution(t, ("Na", "Cl"), rmax=5.0)
    like = md.pair_distribution(t, ("Na", "Na"), rmax=5.0)
    at = np.searchsorted(unlike.r, 3.5)
    assert (unlike.coordination[at], like.coordination[at]) == (6, 0)
    with pytest.raises(md.TrajectoryError, match="Fe"):
        md.pair_distribution(t, ("Na", "Fe"))


def test_ideal_gas() -> None:
    rng = np.random.default_rng(1)
    cell = np.array([[8.0, 0, 0], [2.0, 9.0, 0], [0, 1.0, 10.0]])
    t = trajectory(rng.random((300, 30, 3)) @ cell, cell)
    g = md.pair_distribution(t, rmax=7.5, width=0.5)  # short of its own images
    assert g.g[2:] == pytest.approx(np.full(len(g.g) - 2, 29 / 30), abs=0.05)


# --------------------------------------------------------------------------- diffusion
def test_msd_is_the_average_over_origins() -> None:
    rng = np.random.default_rng(2)
    x = np.cumsum(rng.normal(size=(50, 3, 3)), axis=0) + 100
    direct = [np.mean(((x[lag:] - x[: len(x) - lag]) ** 2).sum(axis=2)) for lag in range(len(x))]
    assert md._msd(x) == pytest.approx(direct, abs=1e-7)


def test_random_walk() -> None:
    rng = np.random.default_rng(3)
    dt, sigma = 0.002, 0.05  # D = σ²/2dt = 0.625 Å²/ps
    steps = rng.normal(scale=sigma, size=(4000, 60, 3))
    walk = np.cumsum(steps, axis=0)
    drift = np.arange(4000)[:, None, None] * np.array([0.01, 0, 0])  # of everything together
    t = trajectory(walk + drift, np.eye(3) * 10, dt=dt)
    (d,) = md.displacements(t)
    assert d.diffusion == pytest.approx(0.625e-4, rel=0.15)
    assert 0 < d.error < 0.2 * d.diffusion
    assert abs(d.diffusion - 0.625e-4) < 4 * d.error
    assert d.exponent == pytest.approx(1, abs=0.1)
    assert "cm²/s" in md.displacement_text(d)


def test_atoms_that_do_not_diffuse() -> None:
    rng = np.random.default_rng(4)
    vibrating = trajectory(rng.normal(scale=0.1, size=(500, 8, 3)), np.eye(3) * 6)
    (d,) = md.displacements(vibrating)
    assert d.diffusion is None
    assert "near their sites" in md.displacement_text(d)
    velocities = rng.normal(size=(1, 8, 3))
    flying = trajectory(np.arange(500)[:, None, None] * 0.01 * velocities, np.eye(3) * 6)
    (d,) = md.displacements(flying)
    assert d.diffusion is None
    assert "fly" in md.displacement_text(d)
    (d,) = md.displacements(vibrating.after(0.48))
    assert "too few" in md.displacement_text(d)
    with pytest.raises(md.TrajectoryError, match="fit"):
        md.displacements(vibrating, (0.1, 3.0))


def test_fixed_atoms_and_the_moving_cell() -> None:
    rng = np.random.default_rng(5)
    x = np.cumsum(rng.normal(scale=0.05, size=(200, 4, 3)), axis=0)
    x[:, :2] = [[0, 0, 0], [2, 2, 2]]
    t = trajectory(x, np.eye(3) * 6, ["Pt", "Pt", "O", "O"])
    assert t.fixed.tolist() == [True, True, False, False]
    assert [d.element for d in md.displacements(t)] == ["O"]
    # atoms carried along by a growing cell do not move
    cells = np.eye(3)[None] * np.linspace(6, 7, 200)[:, None, None]
    s = np.array([[0.1, 0.1, 0.1], [0.6, 0.6, 0.9]])
    carried = trajectory(np.einsum("ai,fij->faj", s, cells), cells)
    assert md.displacements(carried)[0].msd.max() < 1e-12


def test_atoms_folded_back_are_followed() -> None:
    line = np.linspace(0, 2.5, 26)[:, None, None] * np.array([1.0, 0, 0])
    assert md._unwrapped(line % 1.0, (True, True, True)) == pytest.approx(line)
    jump = np.array([[[0.1, 0, 0]], [[0.9, 0, 0]]])
    assert md._unwrapped(jump, (False, True, True)) == pytest.approx(jump)


# --------------------------------------------------------------------------- averages, notes
def test_averages_and_notes() -> None:
    n = 2000
    still = trajectory(np.zeros((n, 32, 3)) + np.arange(n)[:, None, None] * 1e-4, np.eye(3) * 12)
    a = md.averages(still)
    assert a.expected_std == pytest.approx(300 * np.sqrt(2 / 93))
    assert a.drift_mev_atom_ps == pytest.approx(0, abs=1e-9)
    assert md.notes(still) == []
    leaking = dataclasses.replace(still, conserved=still.times * 32 * 0.05)
    assert md.averages(leaking).drift_mev_atom_ps == pytest.approx(50)
    assert "drifts" in md.notes(leaking)[0]

    def with_settings(**values):
        return dataclasses.replace(still, settings=MdSettings(**values))

    svr = {"thermostat": "svr", "target_k": 300.0}
    assert md.averages(with_settings(**svr)).drift_mev_atom_ps is None  # not conserved
    assert md.notes(with_settings(**svr, coupling_steps=100.0)) == []
    assert "within 1 steps" in md.notes(with_settings(**svr, coupling_steps=1.0))[0]
    cold = with_settings(thermostat="svr", target_k=900.0, coupling_steps=100.0)
    assert "not in equilibrium" in md.notes(cold)[0]
    small = trajectory(np.zeros((n, 1, 3)), np.eye(3) * 4)
    assert "periodic images" in md.notes(small)[0]
    assert "Only 0.10 ps" in md.notes(still, 1.9)[0]
    with pytest.raises(md.TrajectoryError, match="leaves nothing"):
        still.after(5.0)


# --------------------------------------------------------------------------- files, CLI
def test_cli(tmp_path, capsys) -> None:
    out = QE / "out" / "si-md.out"
    folder, xyz = tmp_path / "csv", tmp_path / "t.xyz"
    assert main(["md", str(out), "--csv", str(folder), "--xyz", str(xyz)]) == 0
    text = capsys.readouterr().out
    assert "12 steps" in text
    assert "too few steps" in text
    rows = list(csv.reader(io.StringIO((folder / "traces.csv").read_text())))
    assert (rows[0][0], len(rows)) == ("time (ps)", 13)
    assert (folder / "rdf.csv").is_file()
    from ase.io import read

    frames = read(xyz, index=":")
    assert len(frames) == 12
    assert frames[-1].info["time_ps"] == pytest.approx(0.0110154)
    assert main(["md", str(QE / "out" / "si-relax.out")]) == 1
    assert main(["md", str(out), "--fit", "x"]) == 1
