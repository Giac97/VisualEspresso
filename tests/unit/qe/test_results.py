# SPDX-License-Identifier: GPL-3.0-or-later
"""pw.x XML results. Expected numbers are pw.out's (Ry) for the same runs, converted with QE's
constants, so a unit mistake in the reader (Ha vs Ry, bohr vs Å, stress sign) fails here."""

import numpy as np
import pytest

from pwgui.core.qe.results import ResultsError, read_pw_xml
from pwgui.units import BOHR_ANG, RY_BOHR_TO_EV_ANG, RY_EV


@pytest.fixture
def xml_dir(data_dir):
    return data_dir / "qe" / "xml"


def test_si_scf_smearing_with_forces_and_stress(xml_dir) -> None:
    r = read_pw_xml(xml_dir / "si-scf.xml")
    assert r.qe_version == "7.5"
    assert r.exit_status == 0
    assert r.converged
    assert r.n_scf_steps == 7
    assert r.energy_ev == pytest.approx(-93.44957379 * RY_EV, abs=1e-6)
    assert r.fermi_ev == pytest.approx(6.6141, abs=1e-4)
    assert r.homo_ev is None
    assert r.gap_ev is None
    pw_out_forces = np.array([[0.02661766, 0.00213771, -0.01603372]]) * RY_BOHR_TO_EV_ANG
    assert r.forces_ev_ang is not None
    assert np.allclose(r.forces_ev_ang[0], pw_out_forces[0], atol=1e-6)
    assert np.allclose(r.forces_ev_ang.sum(axis=0), 0.0, atol=1e-12)
    assert r.pressure_gpa == pytest.approx(2.129, abs=1e-3)  # pw.out: P = 21.29 kbar
    assert r.stress_gpa is not None
    assert r.stress_gpa[0, 0] == pytest.approx(-2.038, abs=1e-3)  # ASE sign: −20.38 kbar
    assert r.nsym == 1
    assert r.functional == "PBE"
    assert r.total_magnetization is None
    assert r.wall_time_s is not None


def test_final_structure_in_angstrom(xml_dir) -> None:
    s = read_pw_xml(xml_dir / "si-scf.xml").structure
    assert s.kinds == ("Si", "Si")
    assert s.cell[0, 1] == pytest.approx(5.131551291421279 * BOHR_ANG)
    assert s.cell[0, 1] == pytest.approx(5.431 / 2, abs=1e-9)
    assert np.allclose(s.positions[1], [1.40775, 1.35775, 1.32775], atol=1e-6)  # displaced atom
    assert s.pbc == (True, True, True)
    slab = read_pw_xml(xml_dir / "si-scf.xml", pbc=(True, True, False)).structure
    assert slab.pbc == (True, True, False)


def test_insulator_homo_lumo(xml_dir) -> None:
    r = read_pw_xml(xml_dir / "si-fixed.xml")
    assert r.energy_ev == pytest.approx(-93.45129406 * RY_EV, abs=1e-6)
    assert r.homo_ev == pytest.approx(6.2089, abs=1e-4)
    assert r.lumo_ev == pytest.approx(6.9176, abs=1e-4)
    assert r.gap_ev == pytest.approx(0.7087, abs=1e-4)
    assert r.max_force_ev_ang == pytest.approx(0.0, abs=1e-12)
    assert r.nsym == 48
    lines = r.summary_lines()
    assert lines[0].startswith("Total energy   -1271.469")
    assert any(line.startswith("HOMO") and "gap 0.7087 eV" in line for line in lines)


def test_spin_polarized_magnetization(xml_dir) -> None:
    r = read_pw_xml(xml_dir / "fe-spin.xml")
    assert r.energy_ev == pytest.approx(-326.21555510 * RY_EV, abs=1e-5)
    assert r.total_magnetization == pytest.approx(2.11, abs=5e-3)  # pw.out: 2.11 Bohr mag/cell
    assert r.absolute_magnetization == pytest.approx(2.2156, abs=1e-4)
    assert r.site_magnetizations == pytest.approx((2.1488,), abs=1e-4)
    assert r.pressure_gpa == pytest.approx(-702.912, abs=1e-3)  # pw.out: P = -7029.12 kbar
    assert any(line.startswith("Magnetization") for line in r.summary_lines())


def test_errors(tmp_path, xml_dir) -> None:
    with pytest.raises(ResultsError, match=r"no pw\.x XML file"):
        read_pw_xml(tmp_path / "missing.xml")
    bad = tmp_path / "bad.xml"
    bad.write_text("<qes:espresso")
    with pytest.raises(ResultsError, match="cannot read"):
        read_pw_xml(bad)
    partial = tmp_path / "partial.xml"
    text = (xml_dir / "si-scf.xml").read_text()
    partial.write_text(text[: text.index("<output>")] + "</qes:espresso>\n")
    with pytest.raises(ResultsError, match="no <output> section"):
        read_pw_xml(partial)


def test_not_converged_flag(tmp_path, xml_dir) -> None:
    text = (xml_dir / "si-fixed.xml").read_text()
    text = text.replace(
        "<convergence_achieved>true</convergence_achieved>",
        "<convergence_achieved>false</convergence_achieved>",
    )
    path = tmp_path / "nc.xml"
    path.write_text(text)
    r = read_pw_xml(path)
    assert not r.converged
    assert "SCF NOT converged" in r.summary_lines()[1]


def test_steps_from_pw_out(xml_dir, data_dir) -> None:
    """With the run's pw.out, the results list every converged SCF (final values from the XML)."""
    out = data_dir / "qe" / "out" / "si-relax.out"
    r = read_pw_xml(xml_dir / "si-scf.xml", pw_out=out)
    assert len(r.steps) == 4
    assert r.steps[-1].max_force_ev_ang < r.steps[0].max_force_ev_ang
    assert "Ionic steps    4 SCF cycles" in r.summary_lines()
    plain = read_pw_xml(xml_dir / "si-scf.xml")
    assert plain.steps == ()
    assert not any(line.startswith("Ionic steps") for line in plain.summary_lines())


# ------------------------------------------------------------------ results table (M1 WP5)
def table(rows) -> dict[str, tuple]:
    return {row.label: (row.value, row.unit, row.text) for row in rows}


def test_results_table_insulator(xml_dir) -> None:
    from pwgui.core.qe.results import results_table

    r = read_pw_xml(xml_dir / "si-fixed.xml")
    t = table(r.to_table())
    assert t["Total energy"][1:] == ("eV", f"{r.energy_ev:.6f}")
    assert t["Energy per atom"][0] == pytest.approx(r.energy_ev / 2)
    assert t["Band gap"] == (pytest.approx(0.7087, abs=1e-4), "eV", "0.7087")
    assert "Fermi energy" not in t  # an insulator: HOMO/LUMO instead
    assert t["Symmetry operations"][2] == "48"
    assert "Site moments" not in t
    assert "SCF" not in t  # converged: no warning row
    # the stored JSON (a project's results) gives the same table
    assert results_table(r.to_dict()) == r.to_table()


def test_results_table_spin_and_old_records(xml_dir) -> None:
    from pwgui.core.qe.results import results_table

    r = read_pw_xml(xml_dir / "fe-spin.xml")
    t = table(r.to_table())
    assert t["Site moments"][1:] == ("μB", "Fe +2.149")
    assert t["Total magnetization"][2] == f"{r.total_magnetization:.4f}"
    assert t["Pressure (QE's P)"][0] == pytest.approx(-702.912, abs=1e-3)
    stress = t["Stress xx yy zz yz xz xy (tensile +)"]
    assert stress[1] == "GPa"
    assert len(stress[2].split()) == 6
    old = {k: v for k, v in r.to_dict().items() if k not in ("nat", "kinds")}
    t = table(results_table(old))
    assert "Energy per atom" not in t
    assert t["Site moments"][2] == "#1 +2.149"
    assert table(results_table({"energy_ev": -1.0, "converged": False}))["SCF"][0].startswith(
        "not converged"
    )
