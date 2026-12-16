# SPDX-License-Identifier: GPL-3.0-or-later
"""Volumetric data for the viewers (M2 WP9), from the real QE 7.5 fixtures: the workflow's
pp.x steps, downsampling, the periodic grid, isosurface levels, slices and the work-function
profile."""

import json
from dataclasses import replace

import numpy as np
import pytest
from ase.build import bulk, diamond111

from pwgui.core.qe.post_out import read_cube
from pwgui.core.run.jobfile import FORMAT, write_job
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.analysis import RESULTS_FILE
from pwgui.core.workflow.model import Step
from pwgui.core.workflow.volumetric import (
    IsoSettings,
    downsample,
    iso_settings,
    load_volume,
    load_work_function,
    periodic_grid,
    profile_table,
    slice_plane,
    volume_steps,
    volume_structure,
)
from pwgui.errors import PwguiError

SI_STEPS = [
    Step("scf", "scf"),
    Step("density", "pp", parent="scf", options={"plot_num": 0}),
]
FE_STEPS = [Step("scf", "scf"), Step("spin", "pp", parent="scf", options={"plot_num": 6})]
SLAB_STEPS = [
    Step("scf", "scf"),
    Step("potential", "pp", parent="scf", options={"plot_num": 11, "work_function": True}),
]


def workflow_dir(post_run, case: str, structure: Structure, steps, states=None):
    """The fixture's steps in a workflow directory, as the supervisor leaves it."""
    workdir = post_run(case).parent
    recipe = {"root": {"structure": structure.to_dict()}, "steps": [s.to_dict() for s in steps]}
    (workdir / "workflow.json").write_text(json.dumps(recipe))
    states = states or {}
    write_job(
        workdir,
        {
            "format": FORMAT,
            "kind": "workflow",
            "state": "done",
            "name": case,
            "order": [s.name for s in steps],
            "steps": {
                s.name: {"state": states.get(s.name, "done"), "kind": s.kind, "program": s.program}
                for s in steps
            },
        },
    )
    return workdir


def si_dir(post_run):
    return workflow_dir(
        post_run, "si", Structure.from_ase(bulk("Si", "diamond", a=5.431)), SI_STEPS
    )


def slab_dir(post_run):
    atoms = diamond111("Si", size=(1, 1, 4), a=5.431, vacuum=7.0)
    return workflow_dir(post_run, "si-slab", Structure.from_ase(atoms), SLAB_STEPS)


def pt_o_dir(post_run):
    from pwgui.core.structure.io import read_structure

    structure = read_structure(post_run("pt-o-slab") / "scf" / "pw.in")
    return workflow_dir(post_run, "pt-o-slab", structure, SLAB_STEPS)


def test_two_sided_profile(post_run) -> None:
    profile = load_work_function(pt_o_dir(post_run), "potential")
    top, bottom = profile.sides
    assert (top.name, bottom.name) == ("top", "bottom")
    assert top.work_function_ev == pytest.approx(6.0734, abs=1e-3)
    assert bottom.work_function_ev == pytest.approx(5.7692, abs=1e-3)
    assert profile.work_function_ev == pytest.approx(top.work_function_ev)
    assert profile.drop_region is not None
    lo, hi = profile.drop_region
    assert hi > 18.5841611374 > lo  # the drop passes the cell boundary


def test_volume_steps_and_loading(post_run) -> None:
    workdir = si_dir(post_run)
    (step,) = volume_steps(workdir)
    assert (step.name, step.quantity, step.work_function) == ("density", "density", False)
    assert step.title == "Charge density"
    volume = load_volume(step)
    assert volume.shape == (24, 24, 24)
    assert volume.integral() == pytest.approx(8.0, abs=0.05)  # Si's 8 valence electrons
    structure = volume_structure(volume)
    assert structure.formula == "Si2"
    assert np.allclose(structure.cell, volume.cell)


def test_unfinished_pp_steps_are_left_out(post_run) -> None:
    workdir = workflow_dir(
        post_run,
        "si",
        Structure.from_ase(bulk("Si", "diamond", a=5.431)),
        SI_STEPS,
        {"density": "failed"},
    )
    assert volume_steps(workdir) == []
    with pytest.raises(PwguiError, match="no workflow job"):
        volume_steps(workdir / "steps")


def test_downsample_keeps_the_cell(post_run) -> None:
    volume = read_cube(next((si_dir(post_run) / "steps" / "density").glob("*.cube")), "density")
    assert downsample(volume, 24**3) is volume
    small = downsample(volume, 12**3)
    assert small.shape == (12, 12, 12)
    assert np.array_equal(small.cell, volume.cell)
    assert small.values[1, 2, 3] == volume.values[2, 4, 6]
    assert small.integral() == pytest.approx(volume.integral(), rel=0.05)
    assert downsample(volume, 9**3).shape == (8, 8, 8)  # stride 3


def test_periodic_grid_spans_the_whole_cell(post_run) -> None:
    volume = read_cube(next((si_dir(post_run) / "steps" / "density").glob("*.cube")), "density")
    points, values = periodic_grid(volume)
    assert points.shape == (25, 25, 25, 3)
    assert values.shape == (25, 25, 25)
    assert np.allclose(points[0, 0, 0], volume.origin)
    assert np.allclose(points[-1, -1, -1], volume.origin + volume.cell.sum(axis=0))
    assert np.array_equal(values[-1], values[0])  # the wrapped layer
    assert np.array_equal(values[:, :, -1], values[:, :, 0])


def test_iso_settings_per_quantity(post_run) -> None:
    volume = read_cube(next((si_dir(post_run) / "steps" / "density").glob("*.cube")), "density")
    s = iso_settings(volume)
    assert s.low == pytest.approx(volume.values.min())
    assert s.high == pytest.approx(volume.values.max())
    assert np.mean(volume.values > s.default) == pytest.approx(0.15, abs=0.01)
    assert not s.signed
    spin = read_cube(
        next(
            (
                workflow_dir(
                    post_run, "fe", Structure.from_ase(bulk("Fe", "bcc", a=2.83)), FE_STEPS
                )
                / "steps"
                / "spin"
            ).glob("*.cube")
        ),
        "spin_density",
    )
    s = iso_settings(spin)
    assert s.signed
    assert s.low == 0
    assert s.high == pytest.approx(np.abs(spin.values).max())
    assert s.default == pytest.approx(0.2 * s.high)
    elf = replace(volume, quantity="elf", values=np.clip(volume.values, 0, 1))
    assert iso_settings(elf) == IsoSettings(0.0, 1.0, 0.75)
    flat = replace(volume, quantity="potential", values=np.zeros((2, 2, 2)))
    s = iso_settings(flat)
    assert s.high > s.low


def test_slice_plane_geometry(post_run) -> None:
    volume = read_cube(next((si_dir(post_run) / "steps" / "density").glob("*.cube")), "density")
    cut = slice_plane(volume, 2, 6)
    assert cut.values.shape == (24, 24)
    assert np.array_equal(cut.values, volume.values[:, :, 6])
    assert cut.fraction == pytest.approx(0.25)
    a, b = volume.cell[0], volume.cell[1]
    assert np.linalg.norm(cut.u) == pytest.approx(np.linalg.norm(a))
    assert np.linalg.norm(cut.v) == pytest.approx(np.linalg.norm(b))
    assert np.dot(cut.u, cut.v) == pytest.approx(np.dot(a, b))  # the in-plane angle kept
    assert cut.u[1] == 0
    assert slice_plane(volume, 0, 24 + 3).index == 3  # periodic


def test_work_function_profile(post_run) -> None:
    workdir = slab_dir(post_run)
    (step,) = volume_steps(workdir)
    assert step.work_function
    assert step.quantity == "potential"
    assert not (workdir / "steps" / "potential" / RESULTS_FILE).exists()
    profile = load_work_function(workdir, "potential")  # analyzed on demand
    assert (workdir / "steps" / "potential" / RESULTS_FILE).is_file()
    assert profile.axis == 2
    assert len(profile.z) == len(profile.planar) == len(profile.macroscopic) == 96
    assert profile.work_function_ev == pytest.approx(profile.vacuum_level_ev - profile.fermi_ev)
    assert 3.0 < profile.work_function_ev < 6.0
    lo, hi = profile.vacuum_region
    assert lo < hi
    header, rows = profile_table(profile)
    assert header[0] == "z (Å)"
    assert len(rows) == 96
    again = load_work_function(workdir, "potential")  # read from the results file
    assert again.work_function_ev == profile.work_function_ev
