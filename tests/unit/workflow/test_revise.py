# SPDX-License-Identifier: GPL-3.0-or-later
"""Changing a workflow that stopped (M6 WP11): reading its settings back, fixes, what runs again."""

import dataclasses
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.core.qe.options import (
    PROPERTIES,
    CalcOptions,
    PostOptions,
    ScanOptions,
    ScfOptions,
    build_pw,
)
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_out import Diagnosis
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.recipes import plan_from_options
from pwgui.core.workflow.revise import (
    plan_lines,
    plan_retry,
    rebuild,
    suggested_fix,
    with_setting,
    workflow_options,
)
from pwgui.errors import WorkflowError

DATA = Path(__file__).parents[2] / "data"
FULL = PostOptions(
    path="GX",
    dos_step_ev=None,
    gw_check=True,
    bse_solver="haydock",
    mobility_temperatures=(100.0, 300.0),
    mobility_hall="z",
    mobility_impurities_cm3=1e16,
    mobility_concentration_cm3=1e16,
    phonon_mixing=0.3,
)


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def plan(lib, options, a=5.431):
    s = Structure.from_ase(bulk("Si", "diamond", a=a), label="Si")
    calc = build_pw(s, {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, options)
    return plan_from_options(calc, options)


def replan(workflow, options):
    return plan_from_options(rebuild(workflow.root, options), options, workflow.name)


def done(workflow, **states):
    return {**{s.name: "done" for s in workflow.steps}, **states}


OPTIONS = [CalcOptions(occupations="fixed", properties=(p,)) for p in PROPERTIES] + [
    CalcOptions(properties=("dos", "pdos", "wannier", "bader", "work_function")),
    CalcOptions(
        calculation="relax",
        occupations="fixed",
        properties=("bands", "dos", "gw", "bse", "phonons", "mobility"),
        post=FULL,
    ),
    CalcOptions(study="convergence"),
    CalcOptions(study="convergence", scan=ScanOptions(ecutwfc_ry=(20, 33), kspacings=(0.5, 0.21))),
    CalcOptions(study="eos", precision="high", scan=ScanOptions(volume_range=0.05)),
    CalcOptions(study="elastic", scan=ScanOptions(strain_magnitudes=(0.004,))),
    CalcOptions(
        study="phonopy", scan=ScanOptions(phonon_supercell=(2, 2, 2), phonon_displacement=0.02)
    ),
    CalcOptions(study="qha", scan=ScanOptions(phonon_supercell=(1, 1, 1), volume_points=5)),
]


@pytest.mark.parametrize("options", OPTIONS, ids=lambda o: o.study or "+".join(o.properties))
def test_a_workflow_gives_its_settings_back(lib, options) -> None:
    workflow = plan(lib, options)
    found, notes = workflow_options(workflow)
    assert notes == []
    again = replan(workflow, found)
    assert [s.to_dict() for s in again.steps] == [s.to_dict() for s in workflow.steps]
    result = plan_retry(workflow, again, done(workflow))
    assert result.changes == ()
    assert result.again == ()


def test_steps_with_the_same_input_are_kept(lib) -> None:
    workflow = plan(lib, CalcOptions(occupations="fixed", properties=("bands", "gw", "bse")))
    options, _ = workflow_options(workflow)
    changed = replan(workflow, with_setting(options, "bse_valence=2"))
    states = done(workflow, bse="failed", excitons="skipped")
    result = plan_retry(workflow, changed, states, started=done(workflow))
    assert result.again == ("bse", "excitons")
    assert result.changes == ("bse_valence: 3 → 2",)

    # more corrected bands: the nscf run and p2y stay, what reads the GW run does not
    changed = replan(workflow, with_setting(options, "gw_conduction=5"))
    result = plan_retry(workflow, changed, states, started=done(workflow))
    assert result.again == ("gw", "bse", "excitons")
    assert {"scf", "bands", "gwnscf", "p2y", "yinit"} <= set(result.kept)
    assert result.repeated == ("gw", "bse", "excitons")


def test_a_changed_scf_runs_everything_again(lib) -> None:
    workflow = plan(lib, CalcOptions(properties=("bands", "dos")))
    options, _ = workflow_options(workflow)
    softer = dataclasses.replace(options, scf=ScfOptions(mixing_beta=0.3))
    result = plan_retry(workflow, replan(workflow, softer), done(workflow), done(workflow))
    assert result.kept == ()
    assert result.repeated == ("scf", "bands", "nscf", "dos")
    assert result.changes == ("electrons.mixing_beta: default → 0.3",)


def test_added_and_removed_steps(lib) -> None:
    workflow = plan(lib, CalcOptions(properties=("bands", "dos")))
    options, _ = workflow_options(workflow)
    other = dataclasses.replace(options, properties=("bands", "elf"))
    result = plan_retry(workflow, replan(workflow, other), done(workflow), done(workflow))
    assert result.kept == ("scf", "bands")
    assert result.added == ("elf",)
    assert result.again == ("elf",)
    assert result.repeated == ()
    assert result.removed == ("nscf", "dos")
    assert "No longer part of the workflow: nscf, dos (files stay)" in plan_lines(result)


def test_ph_goes_on_with_another_mixing_but_not_with_another_mesh(lib) -> None:
    workflow = plan(lib, CalcOptions(occupations="fixed", properties=("phonons",)))
    options, _ = workflow_options(workflow)
    states = {"scf": "done", "ph": "failed", "q2r": "skipped"}
    started = {"scf", "ph"}
    for setting, fresh in (("phonon_mixing=0.3", ()), ("phonon_qspacing=0.8", ("ph",))):
        changed = replan(workflow, with_setting(options, setting))
        result = plan_retry(workflow, changed, states, started)
        assert result.kept == ("scf",)
        assert result.again[0] == "ph"
        assert result.fresh == fresh


def test_another_structure_or_type_is_refused(lib) -> None:
    workflow = plan(lib, CalcOptions(properties=("bands",)))
    with pytest.raises(WorkflowError, match="structure"):
        plan_retry(workflow, plan(lib, CalcOptions(properties=("bands",)), a=5.5), {})
    for other in (
        CalcOptions(calculation="relax", properties=("bands",)),
        CalcOptions(study="eos"),
    ):
        with pytest.raises(WorkflowError, match="type"):
            plan_retry(workflow, plan(lib, other), {})


def test_run_settings_are_changes_too(lib) -> None:
    workflow = plan(lib, CalcOptions(properties=("bands",)))
    specs = (RunSpec(nprocs=4, npool=2), RunSpec(nprocs=2))
    result = plan_retry(workflow, workflow, {"scf": "done", "bands": "failed"}, {"scf"}, specs)
    assert result.changes == ("MPI processes: 4 → 2", "k-point pools: 2 → default")
    assert result.again == ("bands",)


def fix(code, options=None, spec=None):
    return suggested_fix([Diagnosis(code, "", "")], options or CalcOptions(), spec)


def test_what_a_diagnosis_suggests() -> None:
    assert fix("scf.not_converged").options.scf == ScfOptions(mixing_beta=0.3, max_steps=200)
    again = fix("scf.not_converged", CalcOptions(scf=ScfOptions(mixing_beta=0.3)))
    assert again.options.scf.mixing_beta == 0.15
    assert fix("scf.cholesky").options.scf.diagonalization == "cg"
    bands = CalcOptions(overrides={"system": {"nbnd": 3, "nosym": True}}, post=PostOptions(nbnd=4))
    fixed = fix("bands.too_few", bands).options
    assert fixed.overrides == {"system": {"nosym": True}}
    assert fixed.post.nbnd is None
    assert fix("relax.max_steps").options.relax.max_steps == 100
    assert fix("relax.bfgs_failed").options.relax.algorithm == "fire"
    assert fix("neb.not_converged").options.scan.neb.max_steps == 200
    assert fix("phonon.not_converged").options.post.phonon_mixing == 0.3
    lower = CalcOptions(post=PostOptions(phonon_mixing=0.3))
    assert fix("phonon.not_converged", lower).options.post.phonon_mixing == 0.1
    assert fix("mobility.no_states").options.post.mobility_fine_kspacing == 0.03
    assert fix("run.out_of_memory", spec=RunSpec(nprocs=4, npool=4)).spec.npool is None
    assert fix("run.time_limit", spec=RunSpec(timeout_s=60)).spec.timeout_s == 120


def test_no_fix_changes_nothing() -> None:
    lowest = CalcOptions(post=PostOptions(phonon_mixing=0.1))
    for code, options in (("gw.nan", CalcOptions()), ("phonon.not_converged", lowest)):
        found = fix(code, options, RunSpec(nprocs=2))
        assert (found.options, found.spec, found.notes) == (options, RunSpec(nprocs=2), ())


def test_one_setting_by_name() -> None:
    scan = with_setting(CalcOptions(), "mobility_temperatures=100:300:100")
    assert scan.post.mobility_temperatures == (100.0, 200.0, 300.0)
    options = with_setting(CalcOptions(), "gw_nbnd = 200")
    assert options.post.gw_nbnd == 200
    assert with_setting(options, "gw_nbnd=default").post.gw_nbnd is None
    assert with_setting(options, "mobility_temperatures=100,300").post.mobility_temperatures == (
        100,
        300,
    )
    assert with_setting(options, "gw_check=yes").post.gw_check is True
    assert with_setting(options, "images=9").scan.neb.images == 9
    assert with_setting(options, "volume_points=9").scan.volume_points == 9
    for bad, message in (
        ("gw_nbnd", "NAME=VALUE"),
        ("gw_nbands=3", "gw_nbnd"),
        ("bse_valence=few", "not a value"),
        ("neb_final=x", "No setting"),
    ):
        with pytest.raises(WorkflowError, match=message):
            with_setting(options, bad)


def test_a_workflow_from_before_a_setting_existed(lib) -> None:
    """Its steps lack the setting: that is the default, not something unreadable or changed."""
    options = CalcOptions(occupations="fixed", properties=("mobility",))
    workflow = plan(lib, options)
    new = ("mobility_hall", "mobility_impurities_cm3", "mobility_sheet_cm2")
    steps = [
        dataclasses.replace(s, options={k: v for k, v in s.options.items() if k not in new})
        for s in workflow.steps
    ]
    old = dataclasses.replace(workflow, steps=tuple(steps))
    found, notes = workflow_options(old)
    assert notes == []
    changed = replan(old, with_setting(found, "mobility_hall=z"))
    result = plan_retry(old, changed, done(old))
    assert result.changes == ("mobility_hall: default → z",)
    odd = [dataclasses.replace(s, options={**s.options, "mobility_new": 1}) for s in steps]
    assert workflow_options(dataclasses.replace(old, steps=tuple(odd)))[1]
