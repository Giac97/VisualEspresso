# SPDX-License-Identifier: GPL-3.0-or-later
"""EPW inputs, file names, band edges and output (M6 WP9)."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk, fcc111

from pwgui.config import Config
from pwgui.core.qe import epw, wannier
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec, build_command
from pwgui.core.structure.model import Structure
from pwgui.core.structure.symmetry import crystal_rotations

DATA = Path(__file__).parents[2] / "data"
POST = PostOptions(phonon_qspacing=0.7, wannier_num_wann=8)


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si_calc(lib, atoms=None, **options):
    s = Structure.from_ase(atoms if atoms is not None else bulk("Si", "diamond", a=5.431))
    settings = {"occupations": "fixed", **options}
    return build_pw(s, {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, CalcOptions(**settings))


def codes(calc, **post) -> dict[str, str]:
    return {i.code: i.level for i in epw.mobility_issues(calc, dataclasses.replace(POST, **post))}


def test_meshes_are_commensurate(lib) -> None:
    s = si_calc(lib).structure
    assert epw.q_mesh(s, POST) == (3, 3, 3)
    assert epw.coarse_mesh(s, POST) == (6, 6, 6)
    # 5 q-points: 6 k-points would do for the spacing, but not for EPW
    assert epw.coarse_mesh(s, dataclasses.replace(POST, phonon_qspacing=0.5)) == (10, 10, 10)
    assert epw.fine_mesh(s, POST) == (41, 41, 41)


def test_silicon_is_supported(lib) -> None:
    assert codes(si_calc(lib)) == {}


def test_refusals(lib) -> None:
    assert codes(si_calc(lib, spin="collinear")) == {"mobility.spin": "error"}
    assert codes(si_calc(lib, occupations="smearing")) == {"mobility.metal": "error"}
    for key in ("nosym", "noinv", "nosym_evc"):
        without = si_calc(lib, overrides={"system": {key: True}})
        assert codes(without) == {"mobility.nosym": "error"}
    magnet = si_calc(lib, spin="noncollinear", per_kind={"starting_magnetization": {"Si": 0.5}})
    assert codes(magnet) == {"mobility.spin": "error"}


def layer(axis=2):
    slab = fcc111("Si", (1, 1, 2), a=5.0, vacuum=8.0)
    slab.pbc = [True, True, False]
    if axis != 2:
        slab.rotate(90, "y", rotate_cell=True)
    return slab


CUTOFF = {"system": {"assume_isolated": "2D"}}


def test_slabs(lib) -> None:
    """Vacuum along z and the 2D Coulomb cutoff; densities are per area."""
    calc = si_calc(lib, layer(), overrides=CUTOFF)
    assert codes(calc) == {}
    assert codes(si_calc(lib, layer())) == {"mobility.cutoff_2d": "error"}
    assert codes(si_calc(lib, layer(axis=0), overrides=CUTOFF)) == {"mobility.periodic": "error"}
    assert codes(calc, mobility_sheet_cm2=0.0) == {"mobility.concentration": "error"}
    assert codes(calc, mobility_hall="z") == {}
    assert codes(calc, mobility_hall="x") == {"mobility.hall": "error"}
    assert codes(calc, mobility_impurities_cm3=1e17) == {"mobility.impurities_2d": "error"}
    setup, _ = epw.epw_setup(calc, POST)
    assert setup is not None
    assert setup.mesh[2] == 1
    assert "system_2d = 'dipole_sp'" in epw.coupling_text(calc, POST, setup, "out", None)
    text = epw.mobility_text(calc, POST, setup, "holes", 1.0, "./out")
    for line in ("system_2d = 'dipole_sp'", "ncarrier = -10000000000.0", "nkf3 = 1", "nqf3 = 1"):
        assert line in text


def test_a_layer_moves_to_the_origin(lib) -> None:
    calc = si_calc(lib, layer(), overrides=CUTOFF)
    moved = epw.layer_root(calc)
    z = moved.structure.positions[:, 2]
    assert z.max() == pytest.approx(-z.min())
    assert np.ptp(z) == pytest.approx(np.ptp(calc.structure.positions[:, 2]))
    assert moved.structure.positions[:, :2] == pytest.approx(calc.structure.positions[:, :2])
    assert epw.layer_root(moved) is moved  # reading the settings back and planning again
    # a layer cut by the cell's boundary is already around z = 0
    wrapped = moved.structure.to_ase()
    wrapped.wrap(pbc=True)
    split = epw.layer_root(si_calc(lib, wrapped, overrides=CUTOFF))
    assert np.ptp(split.structure.positions[:, 2]) > 15
    bulk_calc = si_calc(lib)
    assert epw.layer_root(bulk_calc) is bulk_calc
    field = {**CUTOFF, "control": {"tefield": True, "dipfield": True}}
    assert codes(si_calc(lib, layer(), overrides=field)) == {"mobility.dipole": "error"}


def test_spin_orbit(lib) -> None:
    """Spinors: every band holds one electron, and there are twice as many functions."""
    calc = si_calc(lib, spin="soc")
    assert codes(calc, wannier_num_wann=16) == {}
    assert codes(calc) == {"mobility.num_wann": "error"}  # 8 occupied bands
    setup, _ = epw.epw_setup(calc, dataclasses.replace(POST, wannier_num_wann=16))
    assert setup is not None
    assert setup.num_bands == 24


def test_hall_and_impurities(lib) -> None:
    calc = si_calc(lib)
    setup, _ = epw.epw_setup(calc, POST)
    assert setup is not None
    plain = epw.mobility_text(calc, POST, setup, "electrons", 6.0, "./out")
    assert "bfield" not in plain
    assert "ii_" not in plain
    assert "system_2d" not in plain
    post = dataclasses.replace(
        POST, mobility_hall="y", mobility_impurities_cm3=1e17, mobility_impurity_charge=2.0,
        mobility_concentration_cm3=2e17,
    )  # fmt: skip
    text = epw.mobility_text(calc, post, setup, "holes", 6.0, "./out")
    for line in ("bfieldy = 1.0d-10", "ii_g = .true.", "ii_scattering = .true.", "ii_n = 1.0d17",
                 "ii_charge = 2.0", "ncarrier = -2.0d17"):  # fmt: skip
        assert line in text
    # neither changes the coupling, so a retry keeps that step
    assert epw.coupling_text(calc, post, setup, "out", None) == epw.coupling_text(
        calc, POST, setup, "out", None
    )
    assert epw.mobility_issues(calc, post) == []
    for bad, code, level in (
        ({"mobility_hall": "q"}, "mobility.hall", "error"),
        ({"mobility_impurities_cm3": -1.0}, "mobility.impurities", "error"),
        ({"mobility_impurity_charge": 0.0}, "mobility.impurity_charge", "error"),
        ({"mobility_impurity_charge": 1.0}, "mobility.neutrality", "warning"),
    ):
        found = epw.mobility_issues(calc, dataclasses.replace(post, **bad))
        assert [(i.code, i.level) for i in found] == [(code, level)]
    assert codes(si_calc(lib), wannier_num_wann=4) == {"mobility.num_wann": "error"}
    assert codes(si_calc(lib), wannier_num_wann=None) == {"wannier.num_wann": "error"}


def test_settings(lib) -> None:
    si = si_calc(lib)
    for bad in ((), (0.0,), tuple(range(1, 60))):
        assert codes(si, mobility_temperatures=bad) == {"mobility.temperatures": "error"}
    assert codes(si, mobility_carriers="ions") == {"mobility.carriers": "error"}
    assert codes(si, mobility_concentration_cm3=10.0) == {"mobility.concentration": "error"}
    assert codes(si, mobility_window_ev=0.0) == {"mobility.window": "error"}
    assert codes(si, mobility_window_ev=0.1) == {"mobility.window": "warning"}
    assert codes(si, mobility_fine_kspacing=0.0) == {"mobility.fine_mesh": "error"}
    assert codes(si, mobility_fine_kspacing=0.2) == {"mobility.fine_mesh": "warning"}


def test_occupied_bands_alone_are_never_enough(lib) -> None:
    setup, issues = epw.epw_setup(si_calc(lib), POST)
    assert not issues
    assert setup is not None
    assert (setup.mode, setup.num_wann, setup.fit) == ("erfc", 8, True)
    assert wannier.resolved_mode(si_calc(lib), POST) == "isolated"  # what Wannier90 would use


def test_the_full_mesh_run_keeps_the_symmetry(lib) -> None:
    """EPW sizes arrays by its number of operations and crashed on a run with nosym."""
    si = si_calc(lib)
    setup, _ = epw.epw_setup(si, POST)
    nscf = epw.nscf_for(si, setup)
    assert len(nscf.kpoints.kpts) == 216
    assert nscf.get("system", "nosym") is None
    assert nscf.get("system", "noinv") is None
    assert wannier.nscf_for(si, setup).get("system", "nosym") is True  # Wannier90 needs it


def test_inputs(lib) -> None:
    si = si_calc(lib)
    setup, _ = epw.epw_setup(si, POST)
    fit = wannier.ScdmFit(9.5, 3.25, 8.0, 100, 0.01)
    text = epw.coupling_text(si, POST, setup, "../enscf/out", fit)
    for line in (
        "outdir = '../enscf/out'", "dvscf_dir = './save'", "nbndsub = 8", "wannierize = .true.",
        "epwwrite = .true.", "auto_projections = .true.", "nk1 = 6", "nq1 = 3",
        "num_iter = 5000", "wdata(3) = 'dis_num_iter = 5000'",
    ):  # fmt: skip
        assert f"  {line}\n" in text
    assert "scdm_mu" in text
    assert "dis_froz_max" in text
    assert "scattering" not in text
    post = dataclasses.replace(POST, mobility_temperatures=(300.0, 400.0))
    electrons = epw.mobility_text(si, post, setup, "electrons", 6.59, "./out")
    holes = epw.mobility_text(si, post, setup, "holes", 6.08, "./out")
    assert "  nkf1 = 41\n" in electrons
    assert "  nqf3 = 41\n" in electrons
    assert "  nstemp = 2\n" in electrons
    assert "epwread = .true." in electrons
    density = {t: next(x for x in t.splitlines() if "ncarrier" in x) for t in (electrons, holes)}
    assert "-" not in density[electrons].split("=")[1][:3]
    assert "-" in density[holes].split("=")[1][:3]


def test_explicit_projections(lib) -> None:
    si = si_calc(lib)
    post = dataclasses.replace(
        POST, wannier_projections=("Si:sp3",), wannier_win={"num_print_cycles": 10}
    )
    setup, _ = epw.epw_setup(si, post)
    text = epw.coupling_text(si, post, setup, "out", None)
    assert "proj(1) = 'Si:sp3'" in text
    assert "scdm" not in text
    assert "wdata(4) = 'num_print_cycles = 10'" in text


def test_every_process_is_a_pool(fake_qe) -> None:
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    command = build_command(cfg, "epw.x", RunSpec(nprocs=4, npool=2), "epw.in")
    assert command[command.index("-nk") + 1] == "4"
    assert "-nk" not in build_command(cfg, "epw.x", RunSpec(nprocs=1), "epw.in")
    pw = build_command(cfg, "pw.x", RunSpec(nprocs=4, npool=2), "pw.in")
    assert pw[pw.index("-nk") + 1] == "2"


def ph_files(tmp_path: Path, suffix: str = "1") -> tuple[Path, Path]:
    ph, out = tmp_path / "ph", tmp_path / "scf" / "out"
    ph.mkdir()
    (ph / "pwgui.dyn0").write_text("   2   2   2\n   2\n  0.0 0.0 0.0\n")
    (out / "_ph0" / "pwgui.q_2").mkdir(parents=True)
    (out / "_ph0" / f"pwgui.dvscf{suffix}").write_text("1")
    (out / "_ph0" / "pwgui.q_2" / f"pwgui.dvscf{suffix}").write_text("2")
    return ph, out


@pytest.mark.parametrize("suffix", ["1", ""])  # parallel and serial builds of ph.x
def test_coupling_links(tmp_path, suffix) -> None:
    ph, out = ph_files(tmp_path, suffix)
    links = epw.coupling_links(ph, out, "pwgui")
    assert set(links) == {
        "save/pwgui.phsave", "save/pwgui.dyn_q1", "save/pwgui.dyn_q2",
        "save/pwgui.dvscf_q1", "save/pwgui.dvscf_q2",
    }  # fmt: skip
    assert links["save/pwgui.dvscf_q2"].read_text() == "2"


def test_missing_files_are_named(tmp_path) -> None:
    ph, out = ph_files(tmp_path)
    (out / "_ph0" / "pwgui.q_2" / "pwgui.dvscf1").unlink()
    with pytest.raises(epw.EpwError, match="phonon step has to run again"):
        epw.coupling_links(ph, out, "pwgui")
    with pytest.raises(epw.EpwError, match="q-points"):
        epw.irreducible_qpoints(tmp_path / "nothing.dyn0")
    with pytest.raises(epw.EpwError, match="missing"):
        epw.mobility_links(tmp_path, out, "pwgui", "out")


HR = """ written by a test
           2
           3
    1    1    1
    0    0    0    1    1   -1.0    0.0
    0    0    0    2    1    0.0    0.0
    0    0    0    1    2    0.0    0.0
    0    0    0    2    2    3.0    0.0
    1    0    0    1    1    0.5    0.0
    1    0    0    2    1    0.0    0.0
    1    0    0    1    2    0.0    0.0
    1    0    0    2    2    0.25   0.0
   -1    0    0    1    1    0.5    0.0
   -1    0    0    2    1    0.0    0.0
   -1    0    0    1    2    0.0    0.0
   -1    0    0    2    2    0.25   0.0
"""


def test_band_edges(tmp_path) -> None:
    """Two cosine bands: −1 + cos k and 3 + ½ cos k."""
    path = tmp_path / "hr.dat"
    path.write_text(HR)
    h = epw.read_hamiltonian(path)
    k = np.array([[0.0, 0, 0], [0.25, 0, 0], [0.5, 0, 0]])
    assert h.energies(k) == pytest.approx(np.array([[0, 3.5], [-1, 3], [-2, 2.5]]))
    edges = epw.band_edges(h, (4, 1, 1), 1)
    assert (edges.of("holes"), edges.of("electrons")) == pytest.approx((0.0, 2.5))
    # an odd mesh misses the zone boundary: the edge is the mesh's own
    assert epw.band_edges(h, (3, 1, 1), 1).cbm_ev == pytest.approx(2.75)
    with pytest.raises(epw.EpwError, match="conduction band"):
        epw.band_edges(h, (4, 1, 1), 2)
    path.write_text(HR.replace("3.0    0.0", "0.0    0.0"))
    with pytest.raises(epw.EpwError, match="no gap"):
        epw.band_edges(epw.read_hamiltonian(path), (4, 1, 1), 1)
    path.write_text(HR[:200])
    with pytest.raises(epw.EpwError, match="Hamiltonian"):
        epw.read_hamiltonian(path)


def test_symmetry_of_the_interpolated_bands(tmp_path) -> None:
    """The cosine bands depend on k_x alone: even, but not symmetric under x ↔ y."""
    path = tmp_path / "hr.dat"
    path.write_text(HR)
    h = epw.read_hamiltonian(path)
    even = np.array([np.eye(3), -np.eye(3)], dtype=int)
    swap = np.array([[[0, 1, 0], [1, 0, 0], [0, 0, 1]]])
    for band, edge in ((0, "top"), (1, "bottom")):
        assert epw.symmetry_error(h, even, (4, 4, 1), band, edge) == pytest.approx(0, abs=1e-12)
    # the top at k_x = 0 goes to every k_x: down to −2 eV
    assert epw.symmetry_error(h, swap, (4, 4, 1), 0, "top") == pytest.approx(2.0)


def test_conductivity_mass(tmp_path) -> None:
    """The bottom of 3 + ½ cos k_x: m = ħ²/E'' along x, no conduction along y and z."""
    path = tmp_path / "hr.dat"
    path.write_text(HR)
    h = epw.read_hamiltonian(path)
    cell = np.eye(3) * 4.0
    expected = 3 * epw.HBAR2_ME / (0.5 * 4.0**2)
    dense = epw.conductivity_mass(h, cell, (200, 1, 1), 1, "electrons", 60.0)
    assert dense == pytest.approx(expected, rel=0.03)
    odd = epw.conductivity_mass(h, cell, (201, 1, 1), 1, "electrons", 60.0)
    assert odd == pytest.approx(dense, rel=0.01)
    # −1 + cos k_x has twice the curvature
    holes = epw.conductivity_mass(h, cell, (200, 1, 1), 1, "holes", 60.0)
    assert holes == pytest.approx(expected / 2, rel=0.03)
    # one point, at the minimum, where nothing moves
    assert epw.conductivity_mass(h, cell, (4, 1, 1), 1, "electrons", 60.0) > 100 * expected


# formats of EPW 5.9's prtheader_mob and prtmob
HEADER = """
       Temp     Fermi   {0}         Population SR            Drift {1} mobility
        [K]      [eV]     [cm^-3]      [e per cell]                    [cm^2/Vs]
     =============================================================================================

"""
ROW = """      300.000   6.1950   0.10000E+14   0.00000E+00    {0}    0.109901E-16   -0.329704E-16
                                       0.00000E+00    0.000000E+00    {0}    0.879641E-16
                                       0.33087E-23    0.000000E+00    0.128791-118    {0}
"""


def output(carrier="Elec", end="                0.974293E-06    Max error\n") -> str:
    head = HEADER.format("Elec density", carrier)
    return (
        "      300.000      6.1536       0.100000E+14\n" + head + ROW.format("0.819457E+03")
        + "\n     Iteration number:         1\n" + head + ROW.format("0.500000E+03")
        + "\n     Iteration number:         2\n" + head + ROW.format("0.545058E+03") + "\n" + end
    )  # fmt: skip


def test_reads_the_solution(tmp_path) -> None:
    path = tmp_path / "epw.out"
    path.write_text(output())
    found = epw.read_mobility(path)
    assert found.carrier == "electrons"
    assert found.average == pytest.approx([545.058])
    assert found.average_serta == pytest.approx([819.457])
    assert found.concentration_cm3 == pytest.approx(1e13)
    assert (found.iterations, found.converged) == (2, True)
    assert found.bte[0, 2, 1] == 0.128791e-118  # Fortran drops the E
    message = "     The iteration reached the maximum but did not converge.\n"
    path.write_text(output("Hole", message))
    found = epw.read_mobility(path)
    assert (found.carrier, found.converged) == ("holes", False)


# EPW 5.9 (print_hall), holes and electrons: the field is along z
HALL = """     Summary and Hall factor
     BTE in the self-energy relaxation time approximation (SERTA)
     Mobility tensor without magnetic field     | Hall mobility [cm^2/Vs]
       0.19848E+03   0.35500E-21   0.47648E-14  |   0.38024E-08   0.91896E+02  -0.39841E-10
       0.28400E-21   0.19848E+03  -0.35500E-22  |  -0.91896E+02  -0.13149E-21  -0.63745E-09
      -0.47648E-14  -0.35500E-22   0.19848E+03  |   0.25100E-08   0.27887E-09   0.79850E-07
     Hall factor
       0.191571E-10    0.462992E+00   -0.200726E-12
      -0.462992E+00    0.165620E-24   -0.321159E-11
       0.126457E-10    0.140501E-11    0.402300E-09
     BTE
     Mobility tensor without magnetic field     | Hall mobility [cm^2/Vs]
       0.25675E+03   0.00000E+00   0.47648E-14  |  -0.45428E-03   0.12639E+03  -0.17248E-08
       0.42600E-21   0.25675E+03   0.00000E+00  |  -0.12639E+03  -0.45428E-03   0.24638E-09
       0.47648E-14  -0.28400E-21   0.25675E+03  |  -0.27104E-08  -0.42549E-14   0.27984E-05
     Hall factor
      -0.176938E-05    0.492280E+00   -0.671778E-11
      -0.492280E+00   -0.176936E-05    0.959629E-12
      -0.105566E-10   -0.165721E-16    0.108994E-07
"""


def test_hall_factor(tmp_path) -> None:
    path = tmp_path / "epw.out"
    path.write_text(output("Hole") + HALL)
    found = epw.read_mobility(path, "z")
    assert found.hall_factor == pytest.approx([0.49228])
    # the drift mobility without the field, not the last table's
    assert found.average == pytest.approx([256.75])
    assert found.average_serta == pytest.approx([198.48])
    assert found.hall_mobility == pytest.approx([0.49228 * 256.75])
    assert epw.read_mobility(path, "x").hall_factor == pytest.approx([0.0], abs=1e-9)
    # electrons turn the other way: their normal Hall factor is positive too
    path.write_text(output() + HALL.replace("0.492280", "x").replace("-x", "0.492280")
                    .replace(" x", "-0.492280"))  # fmt: skip
    assert epw.read_mobility(path, "z").hall_factor == pytest.approx([0.49228])
    # a slab's mobility is that in its plane; EPW writes 1 across it
    path.write_text(output("Hole") + HALL.replace("0.25675E+03  |  -0.27", "0.10000E+01  |  -0.27"))
    slab = epw.read_mobility(path, "z", slab=True)
    assert (slab.average[0], slab.bte[0, 2, 2]) == (pytest.approx(256.75), 0.0)
    # EPW's limit is below rounding: its complaint counts only if the error does
    failed = "     The iteration reached the maximum but did not converge.\n"
    field = "     Start solving iterative Boltzmann Transport Equation with B-field\n"
    for error, fine in (("0.109992E-10", True), ("0.109992E-02", False)):
        end = f"     Iteration number:       101\n   {error}    Max error\n{failed}"
        path.write_text(output("Hole") + field + end + HALL)
        found = epw.read_mobility(path, "z")
        assert (found.converged, found.iterations) == (fine, 2)
    path.write_text(output("Hole", failed) + field + HALL)
    assert not epw.read_mobility(path, "z").converged
    path.write_text(output("Hole"))
    assert epw.read_mobility(path).hall_mobility is None
    with pytest.raises(epw.EpwError, match="Hall"):
        epw.read_mobility(path, "z")
    path.write_text(output("Hole") + HALL[: HALL.rindex("Hall factor")])
    with pytest.raises(epw.EpwError):
        epw.read_mobility(path, "z")


def test_screening_wavevector() -> None:
    """The Debye length of silicon with 1e17 carriers per cm³ at 300 K is 13 nm."""
    assert 1 / epw.screening_wavevector(1e17, 300.0, 11.7) == pytest.approx(129.3, rel=0.01)


def test_asymmetry_of_the_tensor() -> None:
    """A cubic crystal has one mobility; a tetragonal one may have two."""
    cell = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) * 2.7
    cubic = crystal_rotations(Structure.from_ase(bulk("Si", "diamond", a=5.4)))
    even = np.array([np.eye(3), -np.eye(3)], dtype=int)

    def mobility(*diagonal: float) -> epw.Mobility:
        tensor = np.diag(diagonal)[None]
        one = np.ones(1)
        return epw.Mobility("holes", 300 * one, one, 1e13, tensor, tensor, 3, True)

    assert mobility(100, 100, 100).asymmetry(cell, cubic) == pytest.approx(0, abs=1e-9)
    assert mobility(90, 90, 120).asymmetry(cell, cubic) == pytest.approx(0.2)
    assert mobility(90, 90, 120).asymmetry(cell, even) == pytest.approx(0, abs=1e-9)


def test_unusable_output(tmp_path) -> None:
    path = tmp_path / "epw.out"
    with pytest.raises(epw.EpwError, match="cannot read"):
        epw.read_mobility(path)
    path.write_text("nothing\n")
    with pytest.raises(epw.EpwError, match="Did EPW finish"):
        epw.read_mobility(path)
    path.write_text(output().replace("0.545058E+03", "         NaN"))
    with pytest.raises(epw.EpwError, match="not a number"):
        epw.read_mobility(path)
