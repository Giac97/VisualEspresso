# SPDX-License-Identifier: GPL-3.0-or-later
"""Yambo GW setup and results (M6 WP7): restrictions, inputs, the quasiparticle table, gaps and
the interpolation of the corrections. Numbers from the ``si-gw`` fixture (Yambo 5.3.0)."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from pwgui.core.qe import gw
from pwgui.core.qe.electronic import read_bands
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import HubbardSpec
from pwgui.core.structure.model import Structure

DATA = Path(__file__).parents[2] / "data"
NC = "Si_ONCV_PBE-1.2.upf"


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def crystal(**changes) -> Structure:
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    return s.replace(op="test", **changes) if changes else s


def slab(tilt: float = 0.0) -> Structure:
    """Two Si atoms in a flat hexagonal cell with vacuum along the third vector."""
    a = 3.87
    return Structure.from_ase(
        Atoms(
            "Si2",
            scaled_positions=[(1 / 3, 2 / 3, 0.5), (2 / 3, 1 / 3, 0.53)],
            cell=[[a, 0, 0], [-a / 2, a * 3**0.5 / 2, 0], [tilt, 0, 15.0]],
            pbc=[True, True, False],
        )
    )


def si(lib, structure=None, pseudo=NC, **options):
    options.setdefault("occupations", "fixed")
    options.setdefault("overrides", {"system": {"ecutwfc": 20.0, "ecutrho": 80.0}})
    return build_pw(structure or crystal(), {"Si": lib.get(pseudo)}, CalcOptions(**options))


def codes(issues) -> set[str]:
    assert all(i.level == "error" for i in issues)
    return {i.code for i in issues}


# ---------------------------------------------------------------------- setup
def test_what_gw_supports(lib) -> None:
    post = PostOptions()
    assert not gw.gw_issues(si(lib), post)
    assert not gw.gw_issues(si(lib, slab()), post)
    assert codes(gw.gw_issues(si(lib, pseudo="Si.pbe-n-kjpaw_psl.1.0.0.UPF"), post)) == {"gw.uspp"}
    assert not gw.gw_issues(si(lib, spin="collinear"), post)
    assert not gw.gw_issues(si(lib, spin="noncollinear"), post)
    magnet = si(lib, spin="soc", per_kind={"starting_magnetization": {"Si": 0.5}})
    assert codes(gw.gw_issues(magnet, post)) == {"gw.spin"}
    for functional, name in (("HSE", "hybrid"), ("SCAN", "meta-GGA"), ("vdw-df2", "van der Waals")):
        overrides = {"system": {"input_dft": functional, "ecutwfc": 20.0, "ecutrho": 80.0}}
        found = gw.gw_issues(si(lib, overrides=overrides), post)
        assert codes(found) == {"gw.functional"}, functional
        assert name in found[0].message
    calc = si(lib)
    with_u = dataclasses.replace(calc, hubbard=HubbardSpec(u={("Si", "3p"): 2.0}))
    assert codes(gw.gw_issues(with_u, post)) == {"gw.hubbard"}
    without = dataclasses.replace(calc, hubbard=HubbardSpec(u={("Si", "3p"): 0.0}))
    assert not gw.gw_issues(without, post)
    overrides = {"system": {"tot_charge": 1.0, "ecutwfc": 20.0, "ecutrho": 80.0}}
    assert codes(gw.gw_issues(si(lib, overrides=overrides), post)) == {"gw.metal"}


def test_geometry_restrictions(lib) -> None:
    post = PostOptions()
    molecule = crystal(pbc=(False, False, False))
    assert codes(gw.gw_issues(si(lib, molecule), post)) == {"gw.periodic"}
    assert codes(gw.gw_issues(si(lib, slab(tilt=1.0)), post)) == {"gw.slab_axis"}
    assert gw.slab_axis(slab()) == 2
    assert gw.slab_axis(crystal()) is None


def test_settings_are_checked(lib) -> None:
    calc = si(lib)
    for change, code in (
        ({"gw_kspacing": 0.0}, "gw.kspacing"),
        ({"gw_valence": 0}, "gw.range"),
        ({"gw_nbnd": 7}, "gw.bands"),  # 4 occupied, 4 conduction bands to correct
        ({"gw_block_ry": 0.0}, "gw.block"),
        ({"gw_block_ry": 81.0}, "gw.block"),
        ({"gw_exchange_ry": 100.0}, "gw.exchange"),
    ):
        assert codes(gw.gw_issues(calc, PostOptions(**change))) == {code}, change
    assert not gw.gw_issues(calc, PostOptions(gw_nbnd=8, gw_block_ry=80.0, gw_exchange_ry=80.0))


def test_the_nscf_run(lib) -> None:
    calc = si(lib, occupations="tetrahedra_opt")
    nscf = gw.nscf_for(calc, PostOptions(gw_nbnd=30, gw_kspacing=0.7))
    assert nscf.get("control", "calculation") == "nscf"
    assert nscf.get("system", "nbnd") == 30
    assert nscf.get("system", "force_symmorphic") is True  # else p2y refuses diamond
    assert nscf.get("system", "nosym") is None  # the irreducible points
    assert nscf.get("system", "occupations") == "fixed"
    assert nscf.kpoints.mesh == (3, 3, 3)
    assert not nscf.validate() or all(i.level != "error" for i in nscf.validate())


def test_automatic_bands_grow_with_the_volume(lib) -> None:
    small = gw.nbnd_for(si(lib), PostOptions())
    assert small == 66  # 40 Å³, 80 eV
    doubled = crystal().to_ase().repeat((1, 1, 2))
    assert gw.nbnd_for(si(lib, Structure.from_ase(doubled)), PostOptions()) in (131, 132)
    assert gw.nbnd_for(si(lib), PostOptions(gw_nbnd=20)) == 20


def test_input(lib) -> None:
    calc = si(lib)
    post = PostOptions(gw_nbnd=20, gw_block_ry=3.0, gw_kspacing=0.7)
    text = gw.gw_text(calc, post)
    lines = text.splitlines()
    assert "NGsBlkXp= 3  Ry" in lines
    assert "EXXRLvcs= 40  Ry" in lines
    assert "VXCRLvcs= 80  Ry" in lines  # all of ecutrho: a smaller one shifts every level
    assert text.count("  1 | 20 |") == 2  # screening and self-energy
    assert "  1|27|1|8|" in lines  # the full mesh bounds the irreducible points
    assert 'GTermKind= "BG"' in lines
    assert "CUTGeo" not in text
    assert "  1.000000 | 1.000000 | 1.000000 |" in lines
    plain = gw.gw_text(calc, dataclasses.replace(post, gw_terminator=False, gw_exchange_ry=30.0))
    assert 'GTermKind= "none"' in plain
    assert "EXXRLvcs= 30  Ry" in plain
    edges = gw.gw_text(calc, post, bands=10, block_ry=1.5, edges_only=True)
    assert "  1|27|4|5|" in edges
    assert "NGsBlkXp= 1.5  Ry" in edges
    assert edges.count("  1 | 10 |") == 2


def test_input_of_a_slab_truncates_the_interaction(lib) -> None:
    text = gw.gw_text(si(lib, slab()), PostOptions(gw_nbnd=20))
    assert 'CUTGeo= "slab z"' in text
    assert "  1.000000 | 1.000000 | 0.000000 |" in text  # q → 0 in the plane


def test_check_points(lib) -> None:
    points = gw.check_points(si(lib), PostOptions(gw_nbnd=40, gw_block_ry=6.0))
    assert [(p.name, p.bands, p.block_ry, p.parameter) for p in points] == [
        ("gwb50", 20, 6.0, "bands"),
        ("gwb75", 30, 6.0, "bands"),
        ("gwg50", 40, 3.0, "block"),
        ("gwg75", 40, 4.5, "block"),
    ]
    few = gw.check_points(si(lib), PostOptions(gw_nbnd=8))
    assert few[0].bands == 5  # never fewer than the gap needs


# ---------------------------------------------------------------------- results
def test_quasiparticle_table(post_run) -> None:
    steps = post_run("si-gw")
    table = gw.read_qp(steps / "gw")
    assert table.block_size == 51
    assert len(table.k) == 4 * 8
    state = (table.k == 1) & (table.band == 5)
    assert table.correction_ev[state][0] == pytest.approx(0.7228, abs=1e-3)
    assert table.z[state][0] == pytest.approx(0.794, abs=1e-3)
    assert gw.read_qp(steps / "gwg50").block_size == gw.read_qp(steps / "gwg75").block_size == 27


def test_table_without_the_extended_columns(tmp_path) -> None:
    (tmp_path / "o-qp.qp").write_text(
        "# X G`s                   :  27 [used]\n"
        "#    K-point            Band               Eo [eV]            E-Eo [eV]       "
        "   Sc|Eo [eV]\n#\n"
        "        1                   4                 0.000000           0.375697    1.740955\n"
    )
    table = gw.read_qp(tmp_path)
    assert table.correction_ev.tolist() == [0.375697]
    assert np.isnan(table.z).all()


def test_the_newest_table_counts(post_run, tmp_path) -> None:
    import os

    old = (post_run("si-gw") / "gw" / "o-qp.qp").read_text()
    (tmp_path / "o-qp.qp").write_text("# stopped\n")
    os.utime(tmp_path / "o-qp.qp", (1, 1))
    (tmp_path / "o-qp.qp_01").write_text(old)  # written by the resumed run
    assert len(gw.read_qp(tmp_path).k) == 32


def test_unreadable_tables(tmp_path) -> None:
    with pytest.raises(gw.GwError, match="Did yambo finish"):
        gw.read_qp(tmp_path)
    head = "#    K-point            Band               Eo [eV]            E-Eo [eV]\n"
    for text, message in (
        ("# nothing\n", "no quasiparticle table"),
        (head + " 1  4  0.0\n", "no quasiparticle table"),
        (head + " 1  4  0.0  ***\n", "unreadable line"),
        (head + " 1  4  0.0  NaN\n", "no solution"),
    ):
        (tmp_path / "o-qp.qp").write_text(text)
        with pytest.raises(gw.GwError, match=message):
            gw.read_qp(tmp_path)


def energies(steps: Path) -> gw.QpEnergies:
    xml = steps / "gwnscf" / "out" / "pwgui.save" / "data-file-schema.xml"
    bands = read_bands(xml)
    kpoints = bands.kpoints @ np.asarray(crystal().cell).T / (2 * np.pi)
    table = gw.read_qp(steps / "gw")
    return gw.arrange(table, kpoints, bands.energies_ev[0], 4, gw.read_mesh(xml))


def test_gaps_on_the_mesh(post_run) -> None:
    qp = energies(post_run("si-gw"))
    assert qp.mesh == (3, 3, 3)
    dft = gw.gap(qp.dft_ev, qp.bands, qp.occupied)
    corrected = gw.gap(qp.qp_ev, qp.bands, qp.occupied)
    assert dft.gap_ev == pytest.approx(0.708, abs=1e-3)
    assert corrected.gap_ev == pytest.approx(1.133, abs=1e-3)
    assert corrected.direct_ev == pytest.approx(3.149, abs=1e-3)
    assert corrected.vbm_k == 0


def test_another_runs_table_is_refused(post_run) -> None:
    steps = post_run("si-gw")
    qp = energies(steps)
    table = gw.read_qp(steps / "gw")
    every = np.zeros((4, 14))
    with pytest.raises(gw.GwError, match="not those of the nscf run"):
        gw.arrange(table, qp.kpoints, every, 4, qp.mesh)
    with pytest.raises(gw.GwError, match="another nscf run"):
        gw.arrange(table, qp.kpoints[:3], every[:3], 4, qp.mesh)


def test_gap_needs_both_sides() -> None:
    with pytest.raises(gw.GwError, match="valence and a conduction"):
        gw.gap(np.zeros((1, 2)), np.array([5, 6]), 4)


# ---------------------------------------------------------------------- interpolation
def test_symmorphic_rotations() -> None:
    assert len(gw.symmorphic_rotations(crystal())) == 24  # 48 with fractional translations


def test_full_mesh(post_run) -> None:
    qp = energies(post_run("si-gw"))
    rotations = gw.symmorphic_rotations(crystal())
    index = gw.full_mesh(qp.kpoints, qp.mesh, rotations)
    assert np.bincount(index.ravel()).tolist() == [1, 8, 6, 12]  # the irreducible weights
    with pytest.raises(gw.GwError, match="3×3×3"):
        gw.full_mesh(qp.kpoints[:3], qp.mesh, rotations)


def test_corrections_are_exact_on_the_mesh_and_periodic(post_run) -> None:
    qp = energies(post_run("si-gw"))
    rotations = gw.symmorphic_rotations(crystal())
    there = gw.interpolate_corrections(qp, rotations, qp.kpoints)
    assert np.allclose(there, qp.correction_ev, atol=1e-9)
    points = np.array([[0.1, 0.2, 0.3]])
    inside = gw.interpolate_corrections(qp, rotations, points)
    assert np.allclose(
        inside, gw.interpolate_corrections(qp, rotations, points + np.array([1, -2, 0]))
    )
    # an equivalent point: time reversal
    assert np.allclose(inside, gw.interpolate_corrections(qp, rotations, -points))


def test_interpolation_reproduces_a_smooth_function() -> None:
    n = (8, 8, 1)
    k = np.array([(i / 8, j / 8, 0.0) for i in range(8) for j in range(8)])
    f = lambda q: 0.5 + 0.1 * np.cos(2 * np.pi * q[:, 0]) * np.cos(2 * np.pi * q[:, 1])  # noqa: E731
    qp = gw.QpEnergies(k, np.array([1]), np.zeros((64, 1)), f(k)[:, None], np.ones((64, 1)), 1, n)
    points = np.array([[0.07, 0.33, 0.0], [0.4, 0.45, 0.2]])
    got = gw.interpolate_corrections(qp, np.eye(3, dtype=int)[None], points)
    assert got[:, 0] == pytest.approx(f(points), abs=2e-3)


# ---------------------------------------------------------------------- failures
def test_error_message_from_the_logs(tmp_path) -> None:
    assert gw.error_message(tmp_path) is None
    (tmp_path / "l_p2y").write_text(" <---> Cell\n[ERROR] First\n[ERROR] Second one\n")
    assert gw.error_message(tmp_path) == "Second one"
    (tmp_path / "LOG").mkdir()  # parallel runs
    (tmp_path / "LOG" / "l-gw_x_CPU_1").write_text(" P1: [ERROR]Too many CPUs\n")
    (tmp_path / "l_p2y").unlink()
    assert gw.error_message(tmp_path) == "Too many CPUs"
