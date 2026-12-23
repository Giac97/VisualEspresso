# SPDX-License-Identifier: GPL-3.0-or-later
"""Parsers of dos.x, projwfc.x and pp.x files (M2 WP5), pinned against the real QE 7.5 outputs
in ``tests/data/qe/post/`` (made by ``tools/make_post_fixtures.py``; after regenerating them,
update the numbers here and in ``test_electronic.py``)."""

import numpy as np
import pytest

from pwgui.core.qe.post_diagnose import diagnose_post
from pwgui.core.qe.post_out import (
    PostOutputError,
    cube_quantity,
    read_cube,
    read_dos,
    read_pdos,
    read_projwfc_out,
)
from pwgui.core.run.local import RunResult


# ---------------------------------------------------------------------------------- dos.x
def test_dos_of_silicon(post_run) -> None:
    dos = read_dos(post_run("si") / "dos" / "pwgui.dos")
    assert dos.nspin == 1
    assert dos.dos.shape == (1, 530)
    assert dos.fermi_ev == 6.671
    assert dos.fermi_down_ev is None
    assert dos.energies_ev[0] == -5.742
    assert dos.integrated[-1] == pytest.approx(23.95)
    # the integrated DOS at the Fermi energy counts the 8 valence electrons
    assert np.interp(dos.fermi_ev, dos.energies_ev, dos.integrated) == pytest.approx(8.0, abs=0.01)


def test_spin_polarized_dos_of_iron(post_run) -> None:
    dos = read_dos(post_run("fe") / "dos" / "pwgui.dos")
    assert dos.nspin == 2
    assert dos.dos.shape == (2, 401)
    assert dos.fermi_ev == 18.706
    assert dos.energies_ev[[0, -1]].tolist() == [5.0, 25.0]  # the Emin/Emax window
    de = dos.energies_ev[1] - dos.energies_ev[0]
    below = dos.energies_ev <= dos.fermi_ev
    up, down = dos.dos[:, below].sum(axis=1) * de
    assert up - down == pytest.approx(2.25, abs=0.1)  # pw.x: total magnetization 2.25
    np.testing.assert_allclose(dos.total, dos.dos[0] + dos.dos[1])


def test_two_fermi_energies_are_read(tmp_path) -> None:
    path = tmp_path / "x.dos"
    path.write_text(
        "#  E (eV)   dosup(E)     dosdw(E)   Int dos(E) EFermi =   10.000  10.500 eV\n"
        "   1.000  0.1000E+00  0.2000E+00  0.3000E+00\n"
    )
    dos = read_dos(path)
    assert (dos.fermi_ev, dos.fermi_down_ev) == (10.0, 10.5)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "no '#' header"),
        ("fake\n", "no '#' header"),
        ("# ik   E (eV)  dos(E)\n 1 0.0 1.0\n", "k-resolved"),
        ("#  E (eV)   dos(E)     Int dos(E)\n", "no data rows"),
        ("#  E (eV)   dos(E)     Int dos(E)\n 1.0 2.0\n", "2 columns, expected 3"),
        ("#  E (eV)   dos(E)     Int dos(E)\n 1.0 x 3.0\n", "unreadable number"),
    ],
)
def test_malformed_dos_files_are_refused(tmp_path, text, match) -> None:
    path = tmp_path / "x.dos"
    path.write_text(text)
    with pytest.raises(PostOutputError, match=match):
        read_dos(path)


def test_missing_dos_file_names_the_path(tmp_path) -> None:
    with pytest.raises(PostOutputError, match="no such file"):
        read_dos(tmp_path / "missing.dos")


# ------------------------------------------------------------------------------ projwfc.x
def test_pdos_of_silicon(post_run) -> None:
    pdos = read_pdos(post_run("si") / "pdos")
    assert pdos.nspin == 1
    assert [(c.atom, c.kind, c.element, c.wfc, c.l) for c in pdos.channels] == [
        (1, "Si", "Si", 1, "s"),
        (1, "Si", "Si", 2, "p"),
        (2, "Si", "Si", 1, "s"),
        (2, "Si", "Si", 2, "p"),
    ]
    assert list(pdos.by_element()) == ["Si"]
    assert list(pdos.by_site()) == ["Si1", "Si2"]
    assert list(pdos.by_orbital()) == ["s", "p"]
    assert list(pdos.by_orbital(atom=2)) == ["s", "p"]
    # the channels add up to projwfc.x's pdos_tot (to its 3-digit rounding)
    np.testing.assert_allclose(pdos.by_element()["Si"], pdos.pdos, atol=0.01)
    np.testing.assert_allclose(sum(pdos.by_orbital().values()), pdos.pdos, atol=0.01)


def test_spin_polarized_pdos_of_iron_with_semicore_states(post_run) -> None:
    pdos = read_pdos(post_run("fe") / "pdos", prefix="pwgui")
    assert pdos.nspin == 2
    assert [c.l for c in pdos.channels] == ["s", "s", "p", "p", "d"]
    orbitals = pdos.by_orbital(element="Fe")
    assert list(orbitals) == ["s", "p", "d"]  # 3s+4s and 3p+4p add up
    assert orbitals["d"].shape == (2, 402)  # projwfc.x has one point more than dos.x
    np.testing.assert_allclose(sum(orbitals.values()), pdos.pdos, atol=0.01)
    assert pdos.by_orbital(element="O") == {}


def test_pdos_file_names_with_spin_orbit_and_labels(tmp_path) -> None:
    head = "# E (eV)  ldos(E)\n"
    (tmp_path / "x.pdos_tot").write_text(
        "# E (eV)  dos(E)    pdos(E)\n 0.0 1.0 0.9\n 1.0 2.0 1.8\n"
    )
    for name in ("x.pdos_atm#2(Fe2)_wfc#1(d_j2.5)", "x.pdos_atm#1(Fe1)_wfc#1(d_j1.5)"):
        (tmp_path / name).write_text(head + " 0.0 0.5\n 1.0 1.0\n")
    (tmp_path / "other.pdos_atm#1(O)_wfc#1(s)").write_text(head + " 0.0 9\n 1.0 9\n")
    pdos = read_pdos(tmp_path)
    assert [(c.atom, c.kind, c.element, c.orbital) for c in pdos.channels] == [
        (1, "Fe1", "Fe", "d3/2"),
        (2, "Fe2", "Fe", "d5/2"),
    ]
    assert list(pdos.by_site()) == ["Fe1", "Fe2"]
    np.testing.assert_allclose(pdos.by_element()["Fe"], [[1.0, 2.0]])


def test_pdos_refusals(tmp_path) -> None:
    with pytest.raises(PostOutputError, match=r"no projwfc.x .pdos_tot"):
        read_pdos(tmp_path)
    (tmp_path / "x.pdos_tot").write_text("# E (eV)  dos(E)    pdos(E)\n 0.0 1.0 0.9\n")
    with pytest.raises(PostOutputError, match=r"no x.pdos_atm"):
        read_pdos(tmp_path)
    (tmp_path / "x.pdos_atm#1(Si)_wfc#1(s)").write_text("# E (eV)  ldos(E)\n 0.5 1.0\n")
    with pytest.raises(PostOutputError, match="energies differ"):
        read_pdos(tmp_path)
    (tmp_path / "y.pdos_tot").write_text("# E (eV)  dos(E)    pdos(E)\n 0.0 1.0 0.9\n")
    with pytest.raises(PostOutputError, match="more than one"):
        read_pdos(tmp_path)


def test_lowdin_charges_of_silicon(post_run) -> None:
    out = read_projwfc_out(post_run("si") / "pdos" / "projwfc.out")
    assert out.spilling == 0.0089
    assert [c.atom for c in out.charges] == [1, 2]
    si = out.charges[0]
    assert (si.total, dict(si.by_l)) == (3.9643, {"s": 1.1597, "p": 2.8046})
    assert si.up is None
    assert si.polarization is None


def test_spin_resolved_lowdin_charges_of_iron(post_run) -> None:
    out = read_projwfc_out(post_run("fe") / "pdos" / "projwfc.out")
    assert out.spilling == 0.0026
    (fe,) = out.charges
    assert fe.total == 15.9588
    assert dict(fe.by_l) == {"s": 2.2575, "p": 6.7426, "d": 6.9588}
    assert fe.up == {"total": 9.1448, "s": 1.1187, "p": 3.3372, "d": 4.6888}
    assert fe.down == {"total": 6.8141, "s": 1.1388, "p": 3.4053, "d": 2.27}
    assert fe.polarization == {"total": 2.3307, "s": -0.02, "p": -0.0681, "d": 2.4188}


def test_projwfc_output_without_charges_is_refused(tmp_path) -> None:
    (tmp_path / "projwfc.out").write_text("     Program PROJWFC v.7.5 starts on ...\n")
    with pytest.raises(PostOutputError, match="Lowdin Charges"):
        read_projwfc_out(tmp_path / "projwfc.out")


# ------------------------------------------------------------------------------------- pp.x
def test_charge_density_cube_integrates_to_the_valence_electrons(post_run) -> None:
    rho = read_cube(post_run("si") / "density" / "pwgui.plot0.cube", "density")
    assert rho.shape == (24, 24, 24)
    assert rho.unit == "e/Å³"
    assert rho.numbers.tolist() == [14, 14]
    # fcc a = 5.431 Å: a1 = (0, a/2, a/2), …
    np.testing.assert_allclose(np.abs(rho.cell), 5.431 / 2 * (1 - np.eye(3)), atol=1e-5)
    assert rho.volume_ang3 == pytest.approx(5.431**3 / 4, rel=1e-5)
    assert rho.integral() == pytest.approx(8.0, abs=1e-3)
    assert rho.values.min() >= 0


def test_spin_density_cube_integrates_to_the_moment(post_run) -> None:
    m = read_cube(post_run("fe") / "spin" / "pwgui.plot6.cube", "spin_density")
    assert m.unit == "μB/Å³"
    assert m.integral() == pytest.approx(2.25, abs=0.01)  # pw.x: total magnetization 2.25


def test_potential_cube_is_in_ev_and_angstrom(post_run) -> None:
    v = read_cube(post_run("si-slab") / "potential" / "pwgui.plot11.cube", "potential")
    assert v.shape == (18, 18, 96)
    assert v.unit == "eV"
    assert v.cell[2] == pytest.approx([0, 0, 19.48727], abs=1e-4)
    # the slab's lowest atom sits at the bottom of the 7 Å vacuum (diamond111(vacuum=7))
    assert v.positions[:, 2].min() == pytest.approx(7.0, abs=1e-5)
    assert v.values.max() == pytest.approx(3.7633, abs=1e-3)


def test_cube_in_angstrom_and_refusals(tmp_path) -> None:
    path = tmp_path / "a.cube"
    path.write_text(
        "comment\nline 2\n    1    0.0 0.0 0.0\n   -2    1.0 0.0 0.0\n"
        "   -1    0.0 2.0 0.0\n   -1    0.0 0.0 3.0\n    1  1.0  0.5 0.5 0.5\n 1.0 3.0\n"
    )
    vol = read_cube(path, "density")
    assert vol.cell.tolist() == [[2.0, 0, 0], [0, 2.0, 0], [0, 0, 3.0]]
    assert vol.positions.tolist() == [[0.5, 0.5, 0.5]]
    assert vol.values.ravel().tolist() == [1.0, 3.0]  # already per Å³
    assert vol.integral() == pytest.approx(2.0 * 12.0)
    path.write_text(path.read_text().replace(" 1.0 3.0\n", " 1.0\n"))
    with pytest.raises(PostOutputError, match="1 values for a 2×1×1 grid"):
        read_cube(path)
    path.write_text("not\na cube\n")
    with pytest.raises(PostOutputError, match="not a cube file"):
        read_cube(path)


def test_cube_quantities() -> None:
    assert [cube_quantity(n) for n in (0, 6, 8, 11, 3, None)] == [
        "density",
        "spin_density",
        "elf",
        "potential",
        "unknown",
        "unknown",
    ]


# ------------------------------------------------------------------------------ diagnoses
def _failed(tmp_path, crash: str | None, status="failed") -> RunResult:
    return RunResult(
        status=status,
        returncode=1,
        workdir=tmp_path,
        command=("projwfc.x",),
        elapsed_s=0.1,
        stdout_path=tmp_path / "x.out",
        stderr_path=tmp_path / "x.err",
        xml_path=None,
        crash_message=crash,
    )


@pytest.mark.parametrize(
    ("crash", "code"),
    [
        # the errore texts of QE 7.5's sources, as RunResult condenses a CRASH file
        (
            "Error in routine read_xml_file (1): fatal error reading xml file",
            "post.missing_save",
        ),
        (
            "Error in routine projwave (1): Cannot project on zero atomic wavefunctions!",
            "post.no_atomic_wfc",
        ),
        ("Error in routine postproc (30): Wrong plot_num", "post.plot_num"),
        (
            "Error in routine dos: (2): tetrahedra integration only with automatic uniform "
            "k_point meshes.",
            "post.tetra_mesh",
        ),
        # EPW, NaCl's electrons with only Γ in the window
        ("task # 0 from prtmeff : error # 1 LU factorization failed", "mobility.no_states"),
        (
            "Error in routine estimate_tc_gap (1): initial guess for gap edge should be > 0.d0",
            "supercond.no_attraction",
        ),
        (
            "Error in routine postproc (1): Post-processing with constrained magnetization "
            "is not available yet",
            "post.constrained_magnetization",
        ),
    ],
)
def test_post_program_failures_are_diagnosed(tmp_path, crash, code) -> None:
    (diagnosis,) = diagnose_post(_failed(tmp_path, crash))
    assert diagnosis.code == code
    assert crash in diagnosis.message


def test_post_diagnoses_need_a_known_failure(tmp_path) -> None:
    assert diagnose_post(_failed(tmp_path, "Error in routine x (1): something else")) == []
    assert diagnose_post(_failed(tmp_path, None)) == []
    assert diagnose_post(_failed(tmp_path, "Wrong plot_num", status="done")) == []
