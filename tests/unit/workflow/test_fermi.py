# SPDX-License-Identifier: GPL-3.0-or-later
"""Fermi surfaces (M9 WP4): the nscf run's checks, and IFermi against a band with a known answer."""

import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from pwgui.core.qe.electronic import BandStructure
from pwgui.core.qe.fermi import fermi_issues, nscf_for
from pwgui.core.qe.kpoints import KMesh
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.structure.model import Structure
from pwgui.core.workflow import fermi_data
from pwgui.core.workflow.recipes import parse_properties, plan_workflow, step_properties
from pwgui.core.workflow.render import render_all
from pwgui.errors import WorkflowError

DATA = Path(__file__).parents[2] / "data"
A = 4.0
HOPPING = 1.0  # eV


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos-metal", DATA / "pseudos"])
    library.refresh()
    return library


def calc(lib, structure, **options):
    table = structure.kind_table()
    pseudos = {kind: lib.for_element(table[kind])[0] for kind in dict.fromkeys(structure.kinds)}
    return build_pw(structure, pseudos, CalcOptions(**{"occupations": "smearing", **options}))


def codes(issues) -> list[str]:
    return [i.code for i in issues]


# ------------------------------------------------------------------------------ the nscf run
def test_issues(lib) -> None:
    metal = calc(lib, Structure.from_ase(bulk("Fe", "bcc", a=2.87)))
    assert codes(fermi_issues(metal, PostOptions())) == []
    assert codes(fermi_issues(metal, PostOptions(fermi_kspacing=0))) == ["fermi.kspacing"]
    fixed = dataclasses.replace(metal, parameters={**metal.parameters, "system": {
        **metal.parameters["system"], "occupations": "fixed"}})  # fmt: skip
    assert codes(fermi_issues(fixed, PostOptions())) == ["fermi.insulator"]
    turned = bulk("Fe", "bcc", a=2.87)
    turned.rotate(17, "z", rotate_cell=True)
    assert codes(fermi_issues(calc(lib, Structure.from_ase(turned)), PostOptions())) == [
        "fermi.orientation"
    ]
    slab = bulk("Fe", "bcc", a=2.87, cubic=True)
    slab.center(vacuum=8, axis=2)
    slab.pbc = (True, True, False)
    found = fermi_issues(calc(lib, Structure.from_ase(slab)), PostOptions())
    assert codes(found) == ["fermi.periodic"]


def test_noncollinear_magnets_are_refused(lib) -> None:
    metal = calc(lib, Structure.from_ase(bulk("Fe", "bcc", a=2.87)))

    def noncollinear(moment: float):
        system = {**metal.parameters["system"], "noncolin": True}
        system["starting_magnetization"] = {"Fe": moment}
        return dataclasses.replace(metal, parameters={**metal.parameters, "system": system})

    assert codes(fermi_issues(noncollinear(0.4), PostOptions())) == ["fermi.noncollinear_magnet"]
    assert codes(fermi_issues(noncollinear(0.0), PostOptions())) == []


def test_step(lib) -> None:
    metal = calc(lib, Structure.from_ase(bulk("Fe", "bcc", a=2.87)))
    nscf = nscf_for(metal, PostOptions(fermi_kspacing=0.4))
    assert isinstance(nscf.kpoints, KMesh)
    assert nscf.get("system", "occupations") == "tetrahedra_opt"
    assert not nscf.get("system", "nosym", False)
    wf = plan_workflow(metal, parse_properties("fermi"), PostOptions(fermi_kspacing=0.4))
    assert [s.name for s in wf.steps] == ["scf", "fsnscf"]
    assert step_properties(wf.steps[1]) == ("fermi_surface",)
    rendered = render_all(wf)
    assert "K_POINTS automatic" in (rendered["fsnscf"].text or "")
    bad = plan_workflow(metal, ["fermi_surface"], PostOptions(fermi_kspacing=-1))
    assert "fermi.kspacing" in codes(render_all(bad)["fsnscf"].issues)


# ----------------------------------------------------------------------- the surface itself
def cosine(k: np.ndarray) -> np.ndarray:
    """E = −2t Σ cos(k_i a) at fractional ``k``."""
    return -2 * HOPPING * np.cos(2 * np.pi * k).sum(axis=-1)


def cosine_bands(n: int, levels: tuple[float, ...], shift=0.0, atoms=None) -> tuple:
    """The simple cubic band on the irreducible n³ mesh, one spin per level (relative to it)."""
    spglib = pytest.importorskip("spglib")
    atoms = atoms or Atoms("Po", cell=[A] * 3, pbc=True)
    cell = (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers)
    mapping, grid = spglib.get_ir_reciprocal_mesh([n] * 3, cell, is_shift=[0] * 3)
    k = grid[np.unique(mapping)] / n
    energies = np.array([[cosine(k) - level, cosine(k) + 50, cosine(k) - 50] for level in levels])
    bands = BandStructure(
        np.sort(energies.transpose(0, 2, 1), axis=-1),
        k * 2 * np.pi / A,
        np.zeros(len(k)),
        (),
        0.0,
        nelec=0.0,
    )
    return Structure.from_ase(atoms), bands


def exact_dos(level: float, width: float = 0.05) -> float:
    q = (np.arange(140) + 0.5) / 140
    e = cosine(np.stack(np.meshgrid(q, q, q), -1))
    return float(np.exp(-(((e - level) / width) ** 2)).mean() / width / np.sqrt(np.pi))


@pytest.mark.parametrize(
    ("level", "topology"), [(-3.0, "closed"), (0.5, "open along all directions")]
)
def test_known_band(level, topology) -> None:
    pytest.importorskip("ifermi")
    structure, bands = cosine_bands(8, (level,))
    sheets, zone, dos, electrons = fermi_data.compute(structure, bands, mesh_size=512)
    assert {s.topology for s in sheets} == {topology}
    assert {s.band for s in sheets} == {2}  # the first is full, the third empty
    for s in sheets:
        centre = s.vertices[s.faces].mean(axis=1)
        exact = 2 * HOPPING * A * np.linalg.norm(np.sin(centre * A), axis=1)
        exact *= 1e-10 / fermi_data.HBAR_EV_S
        assert s.speed == pytest.approx(exact, rel=0.02)
        assert np.max(np.abs(s.vertices)) <= np.pi / A + 1e-6
    assert dos == pytest.approx(2 * exact_dos(level), rel=0.01)
    q = (np.arange(100) + 0.5) / 100
    inside = float((cosine(np.stack(np.meshgrid(q, q, q), -1)) < level).mean())
    assert electrons == pytest.approx(2 + 2 * inside, abs=0.03)
    assert len(zone) == 12  # the edges of a cube


def test_spins_and_energy_offset() -> None:
    pytest.importorskip("ifermi")
    structure, bands = cosine_bands(8, (-3.0, -4.0))
    sheets, _, dos, _ = fermi_data.compute(structure, bands)
    assert [s.spin for s in sheets] == [0, 1]
    assert sheets[0].area > sheets[1].area
    assert dos == pytest.approx(exact_dos(-3.0) + exact_dos(-4.0), rel=0.02)
    shifted, *_ = fermi_data.compute(structure, bands, offset_ev=-1.0)
    assert shifted[0].area == pytest.approx(sheets[1].area, rel=0.01)
    none, _, dos, _ = fermi_data.compute(structure, bands, offset_ev=20.0)
    assert (none, dos) == ((), 0.0)


def test_a_different_symmetry_is_an_error() -> None:
    pytest.importorskip("ifermi")
    structure, bands = cosine_bands(8, (-3.0,))
    with pytest.raises(WorkflowError, match="512"):
        fermi_data.compute(
            structure, dataclasses.replace(bands, kpoints=bands.kpoints[:-1]), mesh_size=512
        )
    with pytest.raises(WorkflowError, match="interpolation"):
        fermi_data.compute(structure, bands, interpolation=0)


def test_species_of_one_element_lower_the_symmetry() -> None:
    """pw.x treats Fe1 and Fe2 as different atoms: two in a row along z are not cubic."""
    pytest.importorskip("ifermi")
    atoms = Atoms("Po2", [[0, 0, 0], [0, 0, A]], cell=[A, A, 2 * A], pbc=True)
    same = Structure.from_ase(atoms)
    assert fermi_data._labels(same) is None
    other = Structure.from_ase(atoms, kinds=("Po1", "Po2"))
    assert fermi_data._labels(other).tolist() == [1.0, 2.0]


# -------------------------------------------------------------------------- a real workflow
@pytest.fixture
def aluminium(post_run, lib, tmp_path, monkeypatch) -> Path:
    """The ``al-fermi`` fixture as a finished workflow directory."""
    steps = post_run("al-fermi")
    metal = calc(lib, Structure.from_ase(bulk("Al", "fcc", a=4.05)))
    wf = plan_workflow(metal, ["fermi_surface"], PostOptions(fermi_kspacing=0.3), name="Al")
    workdir = tmp_path / "al"
    shutil.copytree(steps, workdir / "steps")
    (workdir / "workflow.json").write_text(json.dumps(wf.to_dict()))

    class Job:
        def step_states(self) -> dict[str, str]:
            return {"scf": "done", "fsnscf": "done"}

    monkeypatch.setattr("pwgui.core.run.workflow.attach_workflow", lambda _path: Job())
    return workdir


def test_aluminium(aluminium, monkeypatch) -> None:
    pytest.importorskip("ifermi")
    data = fermi_data.load_fermi(aluminium)
    assert data.ready
    assert data.notes == ()
    assert data.electrons == pytest.approx(3, abs=0.03)
    # dos.x gives 0.414 on a denser mesh; free electrons 0.38
    assert 0.38 < data.dos < 0.46
    rows = data.bands()
    assert [b.band for b in rows] == [2, 3]
    assert rows[0].topology == "closed"
    assert sum(b.dos for b in rows) == pytest.approx(data.dos)
    assert set(data.points) == {"Γ", "X", "L", "W", "K", "U"}
    assert np.linalg.norm(data.points["X"]) == pytest.approx(2 * np.pi / 4.05, rel=1e-4)

    def fail(*_args, **_kwargs):
        raise AssertionError("computed again")

    monkeypatch.setattr(fermi_data, "compute", fail)
    again = fermi_data.load_fermi(aluminium)  # stored beside the run
    assert again.bands() == rows
    assert fermi_data.surface_csv(again).count("\n") == 1 + sum(len(s.faces) for s in data.sheets)
    xml = next((aluminium / "steps" / "fsnscf").rglob("data-file-schema.xml"))
    xml.write_text(xml.read_text() + "\n")  # the run was repeated
    with pytest.raises(AssertionError, match="computed again"):
        fermi_data.load_fermi(aluminium)


def test_notes() -> None:
    base = fermi_data.FermiData("x", "fsnscf", "done", electrons=2.9, nelec=3)
    texts = fermi_data._notes(base)
    assert "no surface" in texts[0]
    assert "2.90 electrons instead of 3" in texts[1]
    moved = dataclasses.replace(base, offset_ev=0.3)
    assert len(fermi_data._notes(moved)) == 1  # another energy holds other electrons


def test_unfinished_and_missing(aluminium, monkeypatch, tmp_path) -> None:
    class Job:
        def step_states(self) -> dict[str, str]:
            return {"fsnscf": "running"}

    monkeypatch.setattr("pwgui.core.run.workflow.attach_workflow", lambda _path: Job())
    assert "running" in fermi_data.load_fermi(aluminium).error
    with pytest.raises(WorkflowError):
        fermi_data.load_fermi(tmp_path / "nowhere")


def test_command(aluminium, tmp_path, capsys) -> None:
    pytest.importorskip("ifermi")
    from pwgui.cli.main import main

    out = tmp_path / "fs.csv"
    assert main(["fermi", str(aluminium), "--interpolation", "2", "--csv", str(out)]) == 0
    text = capsys.readouterr().out
    assert "E_F = " in text
    assert "closed" in text
    assert out.read_text().startswith("band,spin,kx,ky,kz,area,vx,vy,vz")
    assert main(["fermi", str(tmp_path / "nowhere")]) != 0
