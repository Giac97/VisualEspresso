# SPDX-License-Identifier: GPL-3.0-or-later
"""The Wannier90 property (M5 WP7): steps, inputs, runs with the fake programs, analysis and
deck export."""

import sys
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.export import ExportError, export_workflow_deck
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.analysis import analysis_summary, load_step_results
from pwgui.core.workflow.recipes import (
    parse_properties,
    plan_workflow,
    properties_missing_programs,
    step_properties,
    unavailable_properties,
)
from pwgui.core.workflow.render import render_all, render_step

DATA = Path(__file__).parents[2] / "data"
PAW = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si_calc(lib, **options):
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    return build_pw(s, {"Si": lib.get(PAW)}, CalcOptions(**options))


def insulator(lib, post: PostOptions | None = None):
    calc = si_calc(lib, occupations="fixed")
    return plan_workflow(calc, ["wannier"], post or PostOptions(wannier_kspacing=0.6))


def test_the_recipe_is_five_steps_below_the_scf(lib) -> None:
    wf = insulator(lib)
    assert [(s.name, s.kind, s.parent) for s in wf.steps] == [
        ("scf", "pw", None),
        ("wnscf", "nscf", "scf"),
        ("w90pp", "w90pp", "wnscf"),
        ("pw2wan", "pw2wan", "w90pp"),
        ("w90", "w90", "pw2wan"),
        ("wbands", "bands", "scf"),  # DFT bands where Wannier90 interpolated, after it ran
    ]
    assert [s.program for s in wf.steps[1:]] == [
        "pw.x",
        "wannier90.x",
        "pw2wannier90.x",
        "wannier90.x",
        "pw.x",
    ]
    assert wf.step("w90pp").arguments == ("-pp", "pwgui")
    assert wf.step("w90").arguments == ("pwgui",)
    assert wf.step("w90pp").done_marker == "pwgui.nnkp written"
    assert wf.step("w90").done_marker is None
    assert wf.step("pw2wan").input_name == "pw2wannier90.in"
    assert wf.step("w90").input_name == "pwgui.win"
    assert all(step_properties(s) == ("wannier",) for s in wf.steps[1:])
    # DOS and Wannier90 do not share the nscf run: the mesh and symmetry differ
    both = plan_workflow(si_calc(lib, occupations="fixed"), ["dos", "wannier"], PostOptions())
    assert [s.name for s in both.steps if s.kind == "nscf"] == ["nscf", "wnscf"]
    assert step_properties(both.step("nscf")) == ("dos", "pdos")
    # the plan survives its JSON form
    from pwgui.core.workflow.model import Workflow

    again = Workflow.from_dict(wf.to_dict())
    assert [s.to_dict() for s in again.steps] == [s.to_dict() for s in wf.steps]


def test_property_names_and_availability(lib) -> None:
    assert parse_properties("w90, bands") == ["wannier", "bands"]
    assert "wannier" not in unavailable_properties(si_calc(lib))
    assert "Spin treatment" in unavailable_properties(si_calc(lib, spin="collinear"))["wannier"]
    missing = properties_missing_programs(Config(qe_bin_dir=Path("/nonexistent")))
    assert "wannier" in missing


def test_inputs(lib) -> None:
    rendered = render_all(insulator(lib))
    assert all(r.ok for r in rendered.values()), {n: r.issues for n, r in rendered.items()}
    nscf = rendered["wnscf"].text
    assert nscf is not None
    assert "nosym = .true." in nscf
    assert "calculation = 'nscf'" in nscf
    assert rendered["wnscf"].copy_from == "scf"
    win = rendered["w90pp"].text
    assert win is not None
    assert "num_wann = 4" in win
    assert "mp_grid = 4 4 4" in win
    assert rendered["w90"].text == win
    assert rendered["w90pp"].copy_files == ()
    pw2wan = rendered["pw2wan"].text
    assert pw2wan is not None
    assert "seedname = 'pwgui'" in pw2wan
    assert "outdir = '../wnscf/out'" in pw2wan
    assert "scdm_entanglement = 'isolated'" in pw2wan
    assert rendered["pw2wan"].copy_files == (("w90pp", "pwgui.nnkp"),)
    assert rendered["w90"].copy_files == (
        ("pw2wan", "pwgui.mmn"),
        ("pw2wan", "pwgui.amn"),
        ("pw2wan", "pwgui.eig"),
    )
    # the comparison waits for Wannier90's interpolation points
    assert [n for n, r in rendered.items() if r.provisional] == ["wbands"]


def test_the_comparison_run_uses_wannier90s_points(lib, post_run) -> None:
    from pwgui.core.qe.wannier import read_band_kpoints

    steps = post_run("si-wannier")
    points = read_band_kpoints(steps / "w90" / "pwgui_band.kpt")
    rendered = render_step(insulator(lib), "wbands", steps_dir=steps)
    assert not rendered.provisional
    assert rendered.text is not None
    assert "calculation = 'bands'" in rendered.text
    lines = rendered.text.splitlines()
    assert lines[lines.index("K_POINTS crystal") + 1].strip() == str(len(points))
    assert rendered.copy_from == "scf"
    assert "nbnd = 4" in rendered.text
    assert "nosym" not in rendered.text  # not a Wannier mesh: the points are a path


def test_erfc_waits_for_the_fermi_energy(lib) -> None:
    wf = plan_workflow(
        si_calc(lib, occupations="smearing"),
        ["wannier"],
        PostOptions(wannier_num_wann=8, wannier_kspacing=0.6, wannier_fit=False),
    )
    assert "wproj" not in [s.name for s in wf.steps]
    rendered = render_all(wf)
    assert [n for n, r in rendered.items() if r.provisional] == [
        "w90pp",
        "pw2wan",
        "w90",
        "wbands",
    ]
    known = render_step(wf, "pw2wan", fermi={"scf": 6.25})
    assert not known.provisional
    assert known.text is not None
    assert "scdm_mu = 6.25" in known.text
    assert "dis_froz_max = 6.25" in str(render_step(wf, "w90", fermi={"scf": 6.25}).text)


def test_errors_stop_the_steps_and_name_the_cause(lib) -> None:
    wf = plan_workflow(si_calc(lib, occupations="smearing"), ["wannier"], PostOptions())
    rendered = render_all(wf)
    assert rendered["wnscf"].text is None
    assert {i.code for i in rendered["wnscf"].issues} == {"wannier.num_wann"}
    assert rendered["w90pp"].text is None


@posix
def test_run_with_the_fake_programs(lib, fake_qe, tmp_path) -> None:
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(insulator(lib), tmp_path / "wf", cfg, RunSpec(nprocs=2))
    assert job.wait(timeout_s=60) == "done"
    assert set(job.step_states().values()) == {"done"}
    steps = tmp_path / "wf" / "steps"
    assert (steps / "w90pp" / "pwgui.nnkp").is_file()
    assert (steps / "pw2wan" / "pwgui.nnkp").is_file()  # copied from w90pp
    assert (steps / "w90" / "pwgui.mmn").is_file()  # copied from pw2wan
    commands = {s: e["command"] for s, e in job.info()["steps"].items()}
    assert commands["w90pp"][-2:] == ["-pp", "pwgui"]
    assert commands["w90"][-1] == "pwgui"
    assert "-in" not in commands["w90"]  # Wannier90 takes its seed name, not -in
    assert commands["pw2wan"][-2:] == ["-in", "pw2wannier90.in"]
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    # the fake log has no Final State: the analysis says so instead of raising
    assert "did not finish" in str(check.outcomes["w90"].analysis_error)


@posix
def test_a_failing_wannier90_run_skips_the_rest(lib, fake_qe, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "wannier90.x")
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(insulator(lib), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "failed"
    assert job.step_states() == {
        "scf": "done",
        "wnscf": "done",
        "w90pp": "failed",
        "pw2wan": "skipped",
        "w90": "skipped",
        "wbands": "skipped",
    }


@posix
def test_the_analysis_of_a_real_run(lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-wannier")))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(insulator(lib), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    outcome = check.outcomes["w90"]
    assert outcome.analysis_error is None
    summary = outcome.analysis
    assert summary is not None
    assert summary["kind"] == "wannier"
    assert summary["n_wann"] == 4
    assert summary["total_spread"] == pytest.approx(6.440011687, abs=1e-6)
    assert summary["max_spread"] == pytest.approx(1.61, abs=1e-3)
    assert summary["converged"]
    assert summary["bands"]
    assert analysis_summary(summary) == "4 Wannier functions, spread 6.44 Å²"
    data = load_step_results(job.step_dir("w90"))
    assert data["kind"] == "wannier"
    assert len(data["centres"]) == 4
    assert len(data["band_energies_ev"]) == 45
    assert len(data["omega_history"]) == len(data["iterations"]) == 61
    assert [t[0] for t in data["band_ticks"]][:3] == ["G", "X", "W"]

    from pwgui.core.workflow.wannier_data import load_wannier

    loaded = load_wannier(tmp_path / "wf")
    assert loaded.error == ""
    assert loaded.deviation_error == ""
    assert loaded.summary["n_wann"] == 4
    assert loaded.dft_energies_ev is not None
    assert loaded.dft_energies_ev.shape == (45, 4)
    assert loaded.deviation is not None
    assert loaded.deviation.bands == 4
    assert loaded.deviation.window_max_ev is None  # isolated bands: no frozen window
    assert loaded.deviation.max_ev == pytest.approx(0.337027, abs=1e-5)  # a coarse 4×4×4 mesh


def test_the_deck_runs_each_step_with_its_arguments(lib, tmp_path) -> None:
    deck = export_workflow_deck(insulator(lib), tmp_path / "deck", config=Config())
    script = (deck / "run.sh").read_text()
    assert "run_step w90pp" in script
    assert "-pp pwgui" in script
    assert "'pwgui.nnkp written'" in script or "pwgui.nnkp\\ written" in script
    assert "cp steps/w90pp/pwgui.nnkp steps/pw2wan/pwgui.nnkp" in script
    assert "cp steps/pw2wan/pwgui.mmn steps/w90/pwgui.mmn" in script
    assert (deck / "steps" / "w90" / "pwgui.win").is_file()
    assert (deck / "steps" / "pw2wan" / "pw2wannier90.in").is_file()
    assert (deck / "job.slurm").is_file()
    assert not (deck / "steps" / "wbands").exists()  # only PWGui can add that comparison


def test_a_deck_cannot_know_the_fermi_energy(lib, tmp_path) -> None:
    wf = plan_workflow(
        si_calc(lib, occupations="smearing"), ["wannier"], PostOptions(wannier_num_wann=8)
    )
    with pytest.raises(ExportError, match="Fermi energy"):
        export_workflow_deck(wf, tmp_path / "deck", config=Config())


def test_band_deviation_inside_the_frozen_window() -> None:
    import numpy as np

    from pwgui.core.workflow.wannier_data import band_deviation

    dft = np.array([[0.0, 5.0, 9.0], [1.0, 6.0, 9.5]])
    wannier = dft + np.array([[0.01, -0.02, 3.0], [0.0, 0.04, 3.0]])
    inside = band_deviation(wannier, dft, froz_max_ev=7.0)
    assert (inside.bands, inside.window_max_ev) == (2, 7.0)
    assert inside.max_ev == pytest.approx(0.04)
    assert inside.rms_ev == pytest.approx(np.sqrt((0.01**2 + 0.02**2 + 0.04**2) / 4))
    assert band_deviation(wannier, dft, None).max_ev == pytest.approx(3.0)
    with pytest.raises(ValueError, match="k-points"):
        band_deviation(wannier[:1], dft, None)
    with pytest.raises(ValueError, match="window"):
        band_deviation(wannier, dft, froz_max_ev=-5.0)


# ---------------------------------------------------------------- optics (M5 WP8)
def nc_calc(lib, **options):
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    return build_pw(
        s, {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, CalcOptions(occupations="fixed", **options)
    )


def test_optics_recipe_and_inputs(lib) -> None:
    wf = plan_workflow(nc_calc(lib), ["optics"], PostOptions(optics_kspacing=0.6))
    assert [(s.name, s.kind, s.parent) for s in wf.steps] == [
        ("scf", "pw", None),
        ("onscf", "nscf", "scf"),
        ("epsilon", "eps", "onscf"),
    ]
    assert wf.step("epsilon").program == "epsilon.x"
    assert wf.step("epsilon").input_name == "epsilon.in"
    assert all(step_properties(s) == ("optics",) for s in wf.steps[1:])
    rendered = render_all(wf)
    assert all(r.ok for r in rendered.values()), {n: r.issues for n, r in rendered.items()}
    assert "noinv = .true." in str(rendered["onscf"].text)
    assert "outdir = '../onscf/out'" in str(rendered["epsilon"].text)
    assert parse_properties("eps, dielectric") == ["optics"]


def test_optics_refuses_paw_files(lib) -> None:
    wf = plan_workflow(si_calc(lib, occupations="fixed"), ["optics"], PostOptions())
    rendered = render_all(wf)
    assert rendered["onscf"].text is None
    assert {i.code for i in rendered["onscf"].issues} == {"optics.uspp"}
    assert "optics.uspp" in {i.code for i in rendered["epsilon"].issues}
    assert "norm-conserving" in unavailable_properties(si_calc(lib))["optics"]
    assert "optics" not in unavailable_properties(nc_calc(lib))


@posix
def test_optics_run_and_analysis(lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-optics")))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    wf = plan_workflow(nc_calc(lib), ["optics"], PostOptions())
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec(nprocs=2))
    assert job.wait(timeout_s=60) == "done"
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    outcome = check.outcomes["epsilon"]
    assert outcome.analysis_error is None
    summary = outcome.analysis
    assert summary is not None
    assert summary["kind"] == "optics"
    assert len(summary["static"]) == 3
    assert 3.0 < summary["peak_ev"][0] < 5.0
    assert analysis_summary(summary).startswith("ε₁(0) = ")
    data = load_step_results(job.step_dir("epsilon"))
    assert len(data["energies_ev"]) == 151
    assert len(data["eps2"][0]) == 3


@posix
def test_optics_without_replay_uses_the_fake_files(lib, fake_qe, tmp_path) -> None:
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(
        plan_workflow(nc_calc(lib), ["optics"], PostOptions()), tmp_path / "wf", cfg, RunSpec()
    )
    assert job.wait(timeout_s=60) == "done"
    assert (job.step_dir("epsilon") / "epsr_pwgui.dat").is_file()
    commands = job.info()["steps"]["epsilon"]["command"]
    assert commands[-2:] == ["-in", "epsilon.in"]


# ---------------------------------------------------------------- TDDFPT (M5 WP8, part 2)
def gamma_calc(lib):
    from pwgui.core.qe.kpoints import KGamma

    return nc_calc(lib, kpoints=KGamma())


def test_tddfpt_recipes_and_inputs(lib) -> None:
    wf = plan_workflow(gamma_calc(lib), ["tddfpt"], PostOptions(tddfpt_itermax=50))
    assert [(s.name, s.kind, s.parent) for s in wf.steps] == [
        ("scf", "pw", None),
        ("tdlanczos", "tdl", "scf"),
        ("tdspectrum", "tds", "tdlanczos"),
    ]
    assert [s.program for s in wf.steps[1:]] == ["turbo_lanczos.x", "turbo_spectrum.x"]
    assert wf.step("tdlanczos").input_name == "turbo_lanczos.in"
    assert all(step_properties(s) == ("tddfpt",) for s in wf.steps[1:])
    rendered = render_all(wf)
    assert all(r.ok for r in rendered.values()), {n: r.issues for n, r in rendered.items()}
    assert "itermax = 50" in str(rendered["tdlanczos"].text)
    # both read the SCF's outdir in place
    assert "outdir = '../scf/out'" in str(rendered["tdspectrum"].text)
    assert "ipol = 4" in str(rendered["tdspectrum"].text)
    assert parse_properties("tddft, lanczos") == ["tddfpt"]


def test_eels_recipe_and_refusals(lib) -> None:
    wf = plan_workflow(nc_calc(lib), ["eels"], PostOptions(eels_q=(0.0, 0.5, 0.0)))
    assert [(s.name, s.kind) for s in wf.steps] == [
        ("scf", "pw"),
        ("eelslanczos", "eels"),
        ("eelsspectrum", "tds"),
    ]
    assert wf.step("eelslanczos").program == "turbo_eels.x"
    assert all(step_properties(s) == ("eels",) for s in wf.steps[1:])
    rendered = render_all(wf)
    assert all(r.ok for r in rendered.values())
    assert "q2 = 0.5" in str(rendered["eelslanczos"].text)  # a list in the saved recipe
    assert "eels = .true." in str(rendered["eelsspectrum"].text)
    # molecules need Γ, so an automatic mesh is refused with the stable code
    wrong = render_all(plan_workflow(nc_calc(lib), ["tddfpt"], PostOptions()))
    assert {i.code for i in wrong["tdlanczos"].issues} == {"tddfpt.kpoints"}
    assert not wrong["tdlanczos"].ok
    assert "tddfpt" in unavailable_properties(si_calc(lib))  # the PAW file
    assert "eels" in unavailable_properties(si_calc(lib))
    assert "eels" not in unavailable_properties(nc_calc(lib))
    assert set(unavailable_properties(nc_calc(lib, spin="collinear"))) >= {"tddfpt", "eels"}


@posix
@pytest.mark.parametrize(
    ("prop", "case", "step"),
    [("tddfpt", "ch4-tddfpt", "tdspectrum"), ("eels", "si-eels", "eelsspectrum")],
)
def test_tddfpt_run_and_analysis(
    prop, case, step, lib, fake_qe, post_run, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run(case)))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    calc = gamma_calc(lib) if prop == "tddfpt" else nc_calc(lib)
    wf = plan_workflow(calc, [prop], PostOptions())
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec(nprocs=2))
    assert job.wait(timeout_s=60) == "done"
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    outcome = check.outcomes[step]
    assert outcome.analysis_error is None
    summary = outcome.analysis
    assert summary is not None
    assert summary["kind"] == "tddfpt"
    assert summary["mode"] == ("eels" if prop == "eels" else "molecule")
    if prop == "tddfpt":
        assert 10.0 < summary["static_polarizability"] < 20.0
    else:
        assert 15.0 < summary["peak_ev"] < 21.0
        assert summary["static_eps"] > 1.0
    assert "at " in analysis_summary(summary)
    assert "energies_ev" in load_step_results(job.step_dir(step))


# ---------------------------------------------------------------- Bader (M5 WP9)
def test_bader_recipes(lib) -> None:
    paw = plan_workflow(si_calc(lib, occupations="fixed"), ["bader"])
    assert [(s.name, s.kind, s.parent) for s in paw.steps] == [
        ("scf", "pw", None),
        ("bader_valence", "pp", "scf"),
        ("bader_total", "pp", "scf"),
        ("bader", "bader", "bader_valence"),
    ]
    assert [s.options.get("plot_num") for s in paw.steps[1:3]] == [17, 21]
    bader = paw.step("bader")
    assert bader.program == "bader"
    assert bader.arguments == (
        "pwgui.plot17.cube",
        "-ref",
        "pwgui.plot21.cube",
        "-b",
        "neargrid",
        "-vac",
        "off",
    )
    assert bader.options["valence"] == [4.0, 4.0]
    assert all(step_properties(s) == ("bader",) for s in paw.steps[1:])
    # without PAW one valence density, and no reference
    nc = plan_workflow(nc_calc(lib), ["bader"])
    assert [s.name for s in nc.steps] == ["scf", "bader_valence", "bader"]
    assert nc.step("bader").arguments == (
        "pwgui.plot0.cube", "-b", "neargrid", "-vac", "off",
    )  # fmt: skip
    assert parse_properties("charges") == ["bader"]


def test_bader_inputs_copy_the_cubes(lib) -> None:
    calc = si_calc(lib, occupations="fixed")
    rendered = render_all(plan_workflow(calc, ["bader"]))
    step = rendered["bader"]
    assert step.copy_files == (
        ("bader_valence", "pwgui.plot17.cube"),
        ("bader_total", "pwgui.plot21.cube"),
    )
    assert {i.code for i in step.issues} == {"bader.grid"}  # 4× ecutwfc is too coarse for PAW
    assert step.ok  # a warning does not stop the run
    assert "plot_num = 17" in str(rendered["bader_valence"].text)
    assert "plot_num = 21" in str(rendered["bader_total"].text)


@posix
def test_bader_run_and_analysis(lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    from pwgui.core.workflow.bader_data import load_bader

    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("na2o-bader")))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"), bader_bin_dir=fake_qe)
    # three atoms like the fixture's Na2O, so that the replayed ACF.dat matches the structure
    from ase.spacegroup import crystal

    atoms = crystal(
        ["Na", "O"],
        [(0.25, 0.25, 0.25), (0, 0, 0)],
        spacegroup=225,
        cellpar=[5.55] * 3 + [90] * 3,
        primitive_cell=True,
    )
    s = Structure.from_ase(atoms, label="Na2O")
    calc = build_pw(
        s,
        {"Na": lib.get("Na.pbe-spn-kjpaw_psl.1.0.0.UPF"), "O": lib.get("O.pz-us-v1.UPF")},
        CalcOptions(occupations="fixed"),
    )
    job = submit_workflow(plan_workflow(calc, ["bader"]), tmp_path / "wf", cfg, RunSpec(nprocs=1))
    assert job.wait(timeout_s=60) == "done"
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    outcome = check.outcomes["bader"]
    assert outcome.analysis_error is None
    summary = outcome.analysis
    assert summary is not None
    assert summary["kind"] == "bader"
    assert summary["kinds"] == ["Na", "Na", "O"]
    assert len(summary["net"]) == 3
    assert analysis_summary(summary).startswith("Na +")
    data = load_bader(tmp_path / "wf")
    assert data.charge is not None
    assert data.all_electron
    assert abs(data.grid_error) < 0.005 or data.coarse
    assert (job.step_dir("bader") / "args.txt").read_text().startswith("args: pwgui.plot17.cube")


# ---------------------------------------------------------------- transport (M5 WP10)
def test_transport_recipe_and_inputs(lib) -> None:
    wf = plan_workflow(
        nc_calc(lib), ["transport"], PostOptions(transport_temperatures=(300.0, 400.0))
    )
    assert [(s.name, s.kind, s.parent) for s in wf.steps] == [
        ("scf", "pw", None),
        ("tnscf", "nscf", "scf"),
        ("btp2i", "btp2i", "tnscf"),
        ("btp2t", "btp2t", "btp2i"),
    ]
    assert all(s.program == "btp2" for s in wf.steps[2:])
    assert all(step_properties(s) == ("transport",) for s in wf.steps[1:])
    assert wf.step("btp2i").arguments[-1] == "../tnscf/out/pwgui.save"
    assert wf.step("btp2t").arguments == ("integrate", "interpolation.bt2", "300,400")
    rendered = render_all(wf)
    assert all(r.ok for r in rendered.values()), {n: r.issues for n, r in rendered.items()}
    assert "nosym" not in str(rendered["tnscf"].text)
    assert rendered["btp2t"].copy_files == (("btp2i", "interpolation.bt2"),)
    assert rendered["btp2i"].copy_files == ()
    assert parse_properties("boltztrap, btp2") == ["transport"]


def test_transport_refuses_slabs_and_missing_temperatures(lib) -> None:
    wf = plan_workflow(nc_calc(lib), ["transport"], PostOptions(transport_temperatures=()))
    rendered = render_all(wf)
    assert "transport.temperature" in {i.code for i in rendered["btp2t"].issues}
    assert not rendered["btp2t"].ok


@posix
def test_transport_run_and_analysis(lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    from pwgui.core.workflow.transport_data import load_transport

    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-transport")))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"), boltztrap2_bin_dir=fake_qe)
    wf = plan_workflow(nc_calc(lib), ["transport"], PostOptions())
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec(nprocs=1))
    assert job.wait(timeout_s=60) == "done"
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    outcome = check.outcomes["btp2t"]
    assert outcome.analysis_error is None
    summary = outcome.analysis
    assert summary is not None
    assert summary["kind"] == "transport"
    assert [n["temperature"] for n in summary["neutral"]] == [300.0, 600.0]
    assert "µV/K" in analysis_summary(summary)
    data = load_transport(tmp_path / "wf")
    assert data.mu_ev is not None
    assert data.seebeck is not None
    assert data.seebeck.shape[0] == 2
    assert data.power_factor() is not None
    assert (job.step_dir("btp2i") / "args.txt").read_text().startswith("args: interpolate")


def synthetic_projwfc(path: Path, mu: float = 8.0, sigma: float = 1.5) -> None:
    """A projwfc.x output whose projectabilities follow an erfc exactly."""
    import math

    lines = [" k = 0.0 0.0 0.0"]
    for i in range(40):
        e = -6.0 + 0.6 * i
        lines += [
            f"==== e({i + 1:4d}) = {e:10.5f} eV ==== ",
            "     psi = 1.000*[#   1]",
            f"    |psi|^2 = {0.5 * math.erfc((e - mu) / sigma):.3f}",
        ]
    path.write_text("\n".join(lines) + "\n")


def test_the_projectability_fit_finds_the_erfc(tmp_path) -> None:
    from pwgui.core.qe.wannier import fit_scdm, read_projectability

    synthetic_projwfc(tmp_path / "projwfc.out")
    fit = fit_scdm(*read_projectability(tmp_path / "projwfc.out"))
    assert fit.mu_ev == pytest.approx(8.0, abs=0.05)
    assert fit.sigma_ev == pytest.approx(1.5, abs=0.05)
    assert fit.froz_ev == pytest.approx(8.0 - 0.906 * 1.5, abs=0.05)
    assert fit.states == 40


def test_a_flat_projectability_has_no_edge(tmp_path) -> None:
    import numpy as np

    from pwgui.core.qe.wannier import WannierError, fit_scdm

    with pytest.raises(WannierError, match="no edge"):
        fit_scdm(np.linspace(-5, 15, 40), np.full(40, 0.99))


def test_projectability_of_a_real_projwfc_output(post_run) -> None:
    from pwgui.core.qe.wannier import read_projectability

    e, p = read_projectability(post_run("si") / "pdos" / "projwfc.out")
    assert e.shape == p.shape
    assert len(e) > 100
    assert p.min() < 0.1  # conduction states
    assert p.max() > 0.99
    assert p[0] == pytest.approx(0.996)  # the first state of the first k-point
    with pytest.raises(Exception, match="projectabilit"):
        read_projectability(post_run("si") / "dos" / "dos.out")


def test_erfc_with_the_fit_adds_a_projwfc_step_and_waits_for_it(lib, tmp_path) -> None:
    wf = plan_workflow(
        si_calc(lib, occupations="smearing"),
        ["wannier"],
        PostOptions(wannier_num_wann=8, wannier_kspacing=0.6),
    )
    assert [s.name for s in wf.steps] == [
        "scf",
        "wnscf",
        "wproj",
        "w90pp",
        "pw2wan",
        "w90",
        "wbands",
    ]
    assert [n for n, r in render_all(wf).items() if r.provisional][:3] == ["w90pp", "pw2wan", "w90"]
    (tmp_path / "wproj").mkdir()
    synthetic_projwfc(tmp_path / "wproj" / "projwfc.out")
    done = render_step(wf, "pw2wan", steps_dir=tmp_path)
    assert not done.provisional
    import re

    def value(text: str, key: str) -> float:
        match = re.search(rf"{key} = ([-\d.]+)", text)
        assert match is not None, text
        return float(match[1])

    assert value(str(done.text), "scdm_mu") == pytest.approx(8.0, abs=0.05)
    assert value(str(done.text), "scdm_sigma") == pytest.approx(1.5, abs=0.05)
    froz = value(str(render_step(wf, "w90", steps_dir=tmp_path).text), "dis_froz_max")
    assert froz == pytest.approx(8.0 - 0.906 * 1.5, abs=0.05)
    assert step_properties(wf.step("wproj")) == ("wannier",)
