# SPDX-License-Identifier: GPL-3.0-or-later
"""Step analysis and its storage (M2 WP5, decision D2): a summary for the results JSON, arrays in
``steps/<name>/results.json.gz``, and the rows of the results table."""

import gzip
import shutil
from pathlib import Path

import numpy as np
import pytest

from pwgui.core.qe.results import results_table
from pwgui.core.workflow.analysis import (
    RESULTS_FILE,
    StepAnalysisError,
    analysis_summary,
    analyze_step,
    load_step_results,
    write_step_results,
)
from pwgui.core.workflow.model import Step
from pwgui.errors import PwguiError

HP_DATA = Path(__file__).parents[2] / "data" / "qe" / "hp"
BANDS = Step("bands", "bands", parent="scf")
DOS = Step("dos", "dos", parent="nscf")
PDOS = Step("pdos", "projwfc", parent="nscf")


def rows(summary) -> dict[str, str]:
    return {r.label: r.text for r in results_table({"electronic": summary})}


def test_bands_step_summary_arrays_and_rows(post_run) -> None:
    steps = post_run("si")
    summary = analyze_step(steps, BANDS, ["Si", "Si"])
    assert summary is not None
    assert summary["kind"] == "bands"
    assert (summary["nk"], summary["nbands"], summary["metal"]) == (67, 12, False)
    assert summary["gap_ev"] == pytest.approx(0.5743, abs=1e-4)
    assert (summary["direct"], summary["vbm_label"], summary["cbm_label"]) == (False, "Γ", None)
    data = load_step_results(steps / "bands")
    assert data["kind"] == "bands"
    assert len(data["energies_ev"]) == 1
    assert len(data["energies_ev"][0]) == 67
    assert len(data["distances"]) == 67
    assert data["ticks"][0] == [0.0, "Γ"]
    table = rows(summary)
    assert table["Band gap (indirect, along the path)"] == "0.5743"
    assert table["Valence band maximum (at Γ)"] == "6.2291"
    assert "Conduction band minimum" in table
    assert table["Smallest direct gap"] == "2.5526"


def test_metal_bands_say_so(post_run) -> None:
    summary = analyze_step(post_run("fe"), BANDS, ["Fe"])
    assert summary is not None
    assert summary["metal"] is True
    assert "vbm_ev" not in summary
    assert rows(summary)["Band gap"] == "none: bands cross the Fermi energy"


def test_dos_step(post_run) -> None:
    steps = post_run("fe")
    summary = analyze_step(steps, DOS, ["Fe"])
    assert summary is not None
    assert (summary["nspin"], summary["fermi_ev"]) == (2, 18.706)
    up, down = summary["dos_at_fermi"]
    assert up > down > 0
    data = load_step_results(steps / "dos")
    assert len(data["dos"]) == 2
    assert len(data["energies_ev"]) == 401
    assert rows(summary)["DOS at the Fermi energy"] == f"{up:.4f}  {down:.4f}"


def test_pdos_step_with_charges(post_run) -> None:
    steps = post_run("fe")
    summary = analyze_step(steps, PDOS, ["Fe"])
    assert summary is not None
    assert summary["spilling"] == 0.0026
    (fe,) = summary["charges"]
    assert (fe["element"], fe["total"], fe["polarization"]) == ("Fe", 15.9588, 2.3307)
    assert summary["fermi_ev"] is None  # the fixture keeps no nscf XML
    data = load_step_results(steps / "pdos")
    assert [c["l"] for c in data["channels"]] == ["s", "s", "p", "p", "d"]
    assert len(data["channels"][4]["ldos"]) == 2
    table = rows(summary)
    assert table["Löwdin charges"] == "Fe1 15.959"
    assert table["Spilling parameter"] == "0.0026"


def test_pp_steps(post_run) -> None:
    density = analyze_step(post_run("si"), Step("density", "pp", "scf", {"plot_num": 0}), ["Si"])
    assert density is not None
    assert (density["kind"], density["quantity"], density["file"]) == (
        "volume",
        "density",
        "pwgui.plot0.cube",
    )
    assert density["grid"] == [24, 24, 24]
    assert density["integral"] == pytest.approx(8.0, abs=1e-3)
    assert rows(density)["Electrons in the cell"] == "8.0000"
    steps = post_run("fe")
    spin = analyze_step(steps, Step("spin", "pp", "scf", {"plot_num": 6}), ["Fe"])
    assert spin is not None
    assert rows(spin)["Integrated moment"] == "2.2538"
    assert not (steps / "spin" / RESULTS_FILE).exists()  # the cube holds the data


def test_work_function_step(post_run) -> None:
    steps = post_run("si-slab")
    step = Step("potential", "pp", "scf", {"plot_num": 11, "work_function": True})
    summary = analyze_step(steps, step, ["Si"] * 4)
    assert summary is not None
    assert summary["kind"] == "work_function"
    assert summary["work_function_ev"] == pytest.approx(5.2829, abs=1e-3)
    assert summary["axis"] == 2
    data = load_step_results(steps / "potential")
    assert len(data["z"]) == len(data["planar"]) == len(data["macroscopic"]) == 96
    table = rows(summary)
    assert table["Work function"] == "5.2829"
    assert set(table) >= {"Vacuum level", "Vacuum level spread"}
    # the Fermi energy comes from the parent SCF
    shutil.rmtree(steps / "scf" / "out")
    with pytest.raises(StepAnalysisError, match=r"cannot read the pw.x XML"):
        analyze_step(steps, step, ["Si"] * 4)


def test_two_sided_work_function_step(post_run) -> None:
    steps = post_run("pt-o-slab")
    step = Step("potential", "pp", "scf", {"plot_num": 11, "work_function": True})
    summary = analyze_step(steps, step, ["Pt", "Pt", "Pt", "O"])
    assert summary is not None
    sides = summary["sides"]
    assert list(sides) == ["top", "bottom"]
    assert sides["top"]["work_function_ev"] == pytest.approx(6.0734, abs=1e-3)
    assert sides["bottom"]["work_function_ev"] == pytest.approx(5.7692, abs=1e-3)
    assert summary["work_function_ev"] == sides["top"]["work_function_ev"]
    table = rows(summary)
    assert table["Work function (top)"] == f"{sides['top']['work_function_ev']:.4f}"
    assert table["Work function (bottom)"] == f"{sides['bottom']['work_function_ev']:.4f}"
    assert "Work function" not in table  # one value per surface, never their mix
    assert set(table) >= {"Vacuum level (top)", "Vacuum level spread (bottom)"}
    assert analysis_summary(summary) == (
        f"work function {sides['top']['work_function_ev']:.3f} eV (top), "
        f"{sides['bottom']['work_function_ev']:.3f} eV (bottom)"
    )
    data = load_step_results(steps / "potential")
    assert data["drop_region"][1] - data["drop_region"][0] == pytest.approx(1.8584, abs=1e-3)
    assert set(data["sides"]) == {"top", "bottom"}


def test_steps_without_analysis_and_failures(post_run, tmp_path) -> None:
    steps = post_run("si")
    assert analyze_step(steps, Step("scf", "scf"), ["Si"]) is None
    assert analyze_step(steps, Step("nscf", "nscf", "scf"), ["Si"]) is None
    (steps / "dos" / "pwgui.dos").write_text("fake\n")  # what the fake dos.x writes
    with pytest.raises(PwguiError, match="no '#' header"):  # the parser's own error
        analyze_step(steps, DOS, ["Si"])
    (steps / "dos" / "pwgui.dos").unlink()
    with pytest.raises(StepAnalysisError, match=r"no dos.x file"):
        analyze_step(steps, DOS, ["Si"])


def test_results_file_is_reproducible_and_versioned(tmp_path) -> None:
    first = write_step_results(tmp_path, "dos", {"x": [1.0, 2.0]}).read_bytes()
    assert write_step_results(tmp_path, "dos", {"x": [1.0, 2.0]}).read_bytes() == first
    assert load_step_results(tmp_path) == {"format": 1, "kind": "dos", "x": [1.0, 2.0]}
    (tmp_path / RESULTS_FILE).write_bytes(gzip.compress(b'{"format": 99}'))
    with pytest.raises(StepAnalysisError, match="format 99"):
        load_step_results(tmp_path)
    with pytest.raises(StepAnalysisError, match="not been analyzed"):
        load_step_results(tmp_path / "missing")


def test_analysis_error_is_a_row() -> None:
    table = {r.label: r.text for r in results_table({"analysis_error": "x.dos: no header"})}
    assert table == {"Analysis": "x.dos: no header"}


def test_one_line_summaries(post_run) -> None:
    """The monitor's steps table and the jobs panel say what each step found."""
    steps = post_run("si")
    bands = analyze_step(steps, BANDS, ["Si", "Si"])
    assert analysis_summary(bands) == "gap 0.574 eV (indirect)"
    assert analysis_summary({"kind": "bands", "metal": True}).startswith("no gap")
    assert analysis_summary({"kind": "bands", "gap_ev": 1.0, "direct": True}).endswith("(direct)")
    assert analysis_summary({"kind": "dos", "dos_at_fermi": [0.5, 0.25]}) == (
        "DOS(E_F) 0.500 / 0.250 states/eV"
    )
    assert analysis_summary({"kind": "pdos", "spilling": 0.0123}) == "spilling 0.0123"
    assert analysis_summary({"kind": "work_function", "work_function_ev": 4.2}) == (
        "work function 4.200 eV"
    )
    assert analysis_summary({"kind": "volume", "quantity": "density", "integral": 8.0}) == (
        "density cube, 8.000 e in the cell"
    )
    assert analysis_summary({"kind": "volume", "quantity": "elf"}) == "elf cube"
    assert analysis_summary(None) == analysis_summary({"kind": "dos"}) == ""


def test_hp_step(tmp_path) -> None:
    """hp.x's U table (real QE 7.5 output, bcc Fe)."""
    stepdir = tmp_path / "hp"
    stepdir.mkdir()
    shutil.copy(HP_DATA / "fe-bcc.Hubbard_parameters.dat", stepdir / "pwgui.Hubbard_parameters.dat")
    summary = analyze_step(tmp_path, Step("hp", "hp", parent="scf"), ["Fe"])
    assert summary == {"kind": "hubbard", "u": [["Fe", "3d", pytest.approx(5.3578)]], "split": []}
    data = load_step_results(stepdir)
    assert data["kind"] == "hubbard"
    assert data["sites"][0]["new_kind"] == "Fe"
    assert analysis_summary(summary) == "U Fe-3d 5.36 eV"
    assert analysis_summary({"kind": "hubbard", "u": [["Ni1", None, 7.9401]]}) == "U Ni1 7.94 eV"
    with pytest.raises(PwguiError, match="Hubbard_parameters"):
        analyze_step(tmp_path, Step("other", "hp", parent="scf"), ["Fe"])


# ---------------------------------------------------------------- QE 7.6's epsilon.x (M8 WP1)
def _as_qe(steps: Path, version: str, spin: str = "", factor: float = 4.0) -> None:
    """The real 7.5 run as another version writes it, with χ times ``factor``."""
    run = steps / "epsilon"
    out = run / "epsilon.out"
    out.write_text(out.read_text().replace("v.7.5", f"v.{version}"))
    for name, one in (("epsr", 1.0), ("epsi", 0.0), ("ieps", 1.0)):
        path = run / f"{name}_pwgui.dat"
        rows = np.loadtxt(path)
        rows[:, 1:] = one + factor * (rows[:, 1:] - one)
        np.savetxt(path, rows)
    nscf = steps / "onscf" / "pw.in"
    nscf.write_text(nscf.read_text().replace("&SYSTEM\n", f"&SYSTEM\n{spin}"))


def _spectra(steps: Path) -> tuple[dict, dict]:
    summary = analyze_step(steps, Step("epsilon", "eps", "onscf"), ["Si", "Si"])
    assert summary is not None
    return summary, load_step_results(steps / "epsilon")


def test_epsilon_of_qe_7_6_is_corrected(post_run) -> None:
    steps = post_run("si-optics")
    _, right = _spectra(steps)
    assert right["note"] == ""
    _as_qe(steps, "7.6")
    summary, found = _spectra(steps)
    assert "four times too large" in summary["note"]
    assert found["note"] == summary["note"]
    for key in ("eps1", "eps2", "ieps"):
        assert np.allclose(found[key], right[key], atol=1e-6), key
    assert np.allclose(found["loss"], right["loss"], atol=1e-5)  # follows from ε₁ and ε₂


@pytest.mark.parametrize(
    ("version", "spin"),
    [
        ("7.5", ""),
        ("7.7", ""),
        ("7.6.1", ""),
        ("7.6", "  nspin = 2\n"),
        ("7.6", "  noncolin = .true.\n"),
    ],
)
def test_other_epsilon_runs_are_left_alone(post_run, version, spin) -> None:
    steps = post_run("si-optics")
    _, before = _spectra(steps)
    _as_qe(steps, version, spin, factor=1.0)
    summary, found = _spectra(steps)
    assert "note" not in summary
    assert np.allclose(found["eps1"], before["eps1"])
