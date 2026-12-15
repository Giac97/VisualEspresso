# SPDX-License-Identifier: GPL-3.0-or-later
"""A workflow's bands, DOS and PDOS for the viewers (M2 WP8), from the real QE 7.5 fixtures:
loading (and analyzing again what older runs lack), the energy reference, band lines broken at
the path's breaks, grouped DOS curves and CSV export."""

import gzip
import json

import numpy as np
import pytest
from ase.build import bulk

from pwgui.core.qe.electronic import AnalysisError
from pwgui.core.run.jobfile import FORMAT, write_job
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.analysis import RESULTS_FILE, load_step_results
from pwgui.core.workflow.electronic_data import (
    band_lines,
    bands_csv,
    bands_table,
    dos_csv,
    dos_curves,
    dos_table,
    energy_reference,
    load_electronic,
    path_breaks,
    with_breaks,
)
from pwgui.core.workflow.model import Step
from pwgui.errors import PwguiError

STEPS = [
    Step("scf", "scf"),
    Step("bands", "bands", parent="scf"),
    Step("nscf", "nscf", parent="scf"),
    Step("dos", "dos", parent="nscf"),
    Step("pdos", "projwfc", parent="nscf"),
]


def finished_workflow(post_run, case: str, structure: Structure, states=None):
    """The fixture's steps in a workflow directory, as the supervisor leaves it."""
    steps = post_run(case)
    workdir = steps.parent
    recipe = {"root": {"structure": structure.to_dict()}, "steps": [s.to_dict() for s in STEPS]}
    (workdir / "workflow.json").write_text(json.dumps(recipe))
    states = states or {}
    write_job(
        workdir,
        {
            "format": FORMAT,
            "kind": "workflow",
            "state": "done",
            "name": case,
            "order": [s.name for s in STEPS],
            "steps": {
                s.name: {"state": states.get(s.name, "done"), "kind": s.kind, "program": s.program}
                for s in STEPS
            },
        },
    )
    return workdir


@pytest.fixture
def si_dir(post_run):
    return finished_workflow(
        post_run, "si", Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    )


@pytest.fixture
def fe_dir(post_run):
    return finished_workflow(post_run, "fe", Structure.from_ase(bulk("Fe", "bcc", a=2.83)))


def test_silicon_loads_bands_dos_and_pdos(si_dir) -> None:
    data = load_electronic(si_dir)
    assert data.name == "si"
    assert data.notes == ()
    assert data.bands is not None
    assert data.dos is not None
    assert data.pdos is not None
    assert data.gapped
    assert data.edges.gap_ev == pytest.approx(0.5743, abs=1e-4)
    assert not data.edges.direct
    assert data.fermi_ev == data.bands.fermi_ev
    assert energy_reference(data, "vbm") == data.edges.vbm_ev
    assert energy_reference(data, "fermi") == data.bands.fermi_ev
    # the analysis stored what the edges need, so the next load reads it directly
    stored = load_step_results(si_dir / "steps" / "bands")
    assert stored["nelec"] == 8
    assert stored["noncollinear"] is False


def test_older_results_are_analyzed_again(si_dir) -> None:
    load_electronic(si_dir)
    path = si_dir / "steps" / "bands" / RESULTS_FILE
    old = json.loads(gzip.decompress(path.read_bytes()))
    del old["nelec"]  # as written before WP8
    path.write_bytes(gzip.compress(json.dumps(old).encode()))
    data = load_electronic(si_dir)
    assert data.gapped
    assert load_step_results(si_dir / "steps" / "bands")["nelec"] == 8


def test_band_lines_leave_path_breaks_open(si_dir) -> None:
    data = load_electronic(si_dir)
    bands = data.bands
    breaks = path_breaks(bands.distances)
    assert len(breaks) == 1  # Γ–X–U|K–Γ–L–W–X: one break
    i = breaks[0]
    assert bands.distances[i] == bands.distances[i + 1]
    assert "|" in bands.label_at(i)
    vbm = energy_reference(data, "vbm")
    lines = band_lines(bands, vbm)
    assert len(lines) == bands.nbands
    assert {line.spin for line in lines} == {0}
    line = lines[3]  # the top valence band
    assert len(line.x) == bands.nk + 1
    assert np.isnan(line.x[i + 1])
    assert np.isnan(line.y[i + 1])
    assert np.nanmax(line.y) == pytest.approx(0.0)  # the VBM is the reference
    assert np.nanmin(lines[4].y) == pytest.approx(data.edges.gap_ev)
    x, y = with_breaks(np.array([0.0, 1.0, 2.0]), np.array([5.0, 6.0, 7.0]))
    assert y.tolist() == [5.0, 6.0, 7.0]
    assert x.tolist() == [0.0, 1.0, 2.0]  # no break: unchanged


def test_dos_curves_by_grouping(si_dir) -> None:
    data = load_electronic(si_dir)
    ef = energy_reference(data)
    assert [c.label for c in dos_curves(data, "total", ef)] == ["Total"]
    assert [c.label for c in dos_curves(data, "element", ef)] == ["Total", "Si"]
    assert [c.label for c in dos_curves(data, "site", ef)] == ["Total", "Si1", "Si2"]
    assert [c.label for c in dos_curves(data, "orbital", ef)] == ["Total", "s", "p"]
    total, si = dos_curves(data, "element", ef)
    assert total.total
    assert not si.total
    assert total.energies_ev[0] == pytest.approx(data.dos.energies_ev[0] - ef)
    # Si's s and p projections hold most of the valence states (the rest is spilling)
    below = si.energies_ev < 0
    projected = np.trapezoid(si.values[0][below], si.energies_ev[below])
    below = total.energies_ev < 0
    assert np.trapezoid(total.values[0][below], total.energies_ev[below]) == pytest.approx(
        8.0, abs=0.2
    )
    assert projected == pytest.approx(8.0 * (1 - 0.0091), abs=0.05)  # spilling 0.0091


def test_csv_export(si_dir) -> None:
    data = load_electronic(si_dir)
    ef = energy_reference(data)
    header, rows = bands_table(data.bands, ef)
    assert header[:3] == ["k (1/Å)", "label", "band 1 (eV)"]
    assert len(header) == 2 + data.bands.nbands
    assert len(rows) == data.bands.nk
    assert rows[0][1] == "Γ"
    text = bands_csv(data.bands, ef)
    assert text.splitlines()[0].startswith("k (1/Å),label,band 1 (eV)")
    assert len(text.splitlines()) == data.bands.nk + 1
    curves = dos_curves(data, "element", ef)
    header, rows = dos_table(curves)
    assert header == ["E (eV)", "Total (states/eV)", "Si (states/eV)"]
    assert len(rows) == len(curves[0].energies_ev)
    # projwfc.x's grid is not dos.x's: interpolated, empty outside its range
    assert all(len(r) == 3 for r in rows)
    assert dos_csv(curves).count("\n") == len(rows) + 1


def test_iron_is_a_spin_polarized_metal(fe_dir) -> None:
    data = load_electronic(fe_dir)
    assert data.bands.nspin == 2
    assert data.edges.metal
    assert not data.gapped
    with pytest.raises(AnalysisError, match="valence band maximum"):
        energy_reference(data, "vbm")
    lines = band_lines(data.bands, energy_reference(data))
    assert {line.spin for line in lines} == {0, 1}
    curves = dos_curves(data, "orbital", energy_reference(data))
    assert [c.label for c in curves] == ["Total", "s", "p", "d"]
    assert curves[0].values.shape[0] == 2
    header, _ = dos_table(curves)
    assert header[1:3] == ["Total up (states/eV)", "Total down (states/eV)"]
    assert bands_table(data.bands, 0.0)[0][2] == "band 1 up (eV)"


def test_steps_that_did_not_finish_are_notes(post_run) -> None:
    workdir = finished_workflow(
        post_run,
        "si",
        Structure.from_ase(bulk("Si", "diamond", a=5.431)),
        {"bands": "failed", "dos": "skipped", "pdos": "skipped"},
    )
    data = load_electronic(workdir)
    assert data.bands is None
    assert data.dos is None
    assert data.empty
    assert data.notes == (
        "Step bands (pw.x): failed.",
        "Step dos (dos.x): skipped.",
        "Step pdos (projwfc.x): skipped.",
    )


def test_unreadable_step_is_a_note(si_dir) -> None:
    (si_dir / "steps" / "dos" / "pwgui.dos").write_text("garbage\n")
    data = load_electronic(si_dir)
    assert data.dos is None
    assert data.bands is not None
    assert len(data.notes) == 1
    assert data.notes[0].startswith("Step dos (dos.x): ")


def test_not_a_workflow(tmp_path) -> None:
    with pytest.raises(PwguiError, match="no workflow job"):
        load_electronic(tmp_path)
