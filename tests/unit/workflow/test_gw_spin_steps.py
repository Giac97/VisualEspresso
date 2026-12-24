# SPDX-License-Identifier: GPL-3.0-or-later
"""GW and BSE workflows with spin (M6 WP15), replayed from real runs."""

import sys

import pytest

from pwgui.config import Config
from pwgui.core.run.export import ExportError, export_workflow_deck
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.workflow.bse_data import load_bse
from pwgui.core.workflow.exciton import exciton_weights, load_exciton_run, weights_csv
from pwgui.core.workflow.gw_data import gw_csv, load_gw
from pwgui.core.workflow.recipes import unavailable_properties
from pwgui.core.workflow.render import render_all, render_step

posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
XML = "out/pwgui.save/data-file-schema.xml"


@pytest.fixture
def cfg(fake_qe) -> Config:
    return Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"), yambo_bin_dir=fake_qe)


def test_offered_for_magnets_and_spin_orbit(spin_workflow) -> None:
    for case in ("hhe", "si-soc"):
        assert not {"gw", "bse"} & set(unavailable_properties(spin_workflow(case).root))
    bad = unavailable_properties(spin_workflow("hhe", tot_magnetization=2).root)
    assert "whole bands" in bad["gw"]


def test_the_scf_tells_how_many_bands_are_filled(spin_workflow, post_run) -> None:
    wf = spin_workflow("hhe", moment=0.0)
    planned = render_all(wf)
    assert planned["gw"].provisional  # the magnetization is only a guess yet
    assert not render_all(spin_workflow("hhe", tot_magnetization=1))["gw"].provisional
    assert not render_all(spin_workflow("si-soc"))["gw"].provisional
    steps = post_run("hhe-gw")
    ready = render_step(wf, "gw", steps_dir=steps)
    assert not ready.provisional
    assert "|1|4|" in ready.text  # two bands up and one down, from the run
    xml = steps / "scf" / XML
    text = xml.read_text()
    start = text.rindex("<total>")
    xml.write_text(text[:start] + "<total>0.62" + text[text.index("</total>", start) :])
    for step in ("gwnscf", "gwbands", "gw", "bse"):
        found = render_step(wf, step, steps_dir=steps)
        assert found.text is None
        assert [i.code for i in found.issues] == ["gw.magnetization"], step


@posix
def test_decks(spin_workflow, cfg, tmp_path) -> None:
    with pytest.raises(ExportError, match="tot_magnetization"):
        export_workflow_deck(spin_workflow("hhe"), tmp_path / "a", config=cfg)
    fixed = spin_workflow("hhe", tot_magnetization=1)
    deck = export_workflow_deck(fixed, tmp_path / "b", config=cfg)
    assert "|1|4|" in (deck / "steps" / "gw" / "yambo.in").read_text()


@posix
def test_a_ferromagnet(spin_workflow, cfg, post_run, tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("hhe-gw")))
    monkeypatch.setenv("PWGUI_FAKE_EXCITON", str(post_run("hhe-exciton")))
    where = tmp_path / "wf"
    job = submit_workflow(spin_workflow("hhe"), where, cfg, RunSpec())
    assert job.wait(timeout_s=90) == "done", job.info()
    _, check = check_workflow(where)
    assert not [o.analysis_error for o in check.outcomes.values() if o.analysis_error]
    data = load_gw(where)
    assert not data.notes
    assert data.energies.down is not None
    assert data.energies.down.occupied == 1
    # the check compares the same bands: its last row is the full run
    assert data.checks[-1].gap_ev == pytest.approx(data.qp_gap.gap_ev, abs=1e-6)
    up, down = data.bands.channels()
    assert up.qp_gap == down.qp_gap
    assert (up.qp_gap.vbm_spin, up.qp_gap.cbm_spin) == (0, 1)
    assert abs(up.dft_ev - down.dft_ev).max() > 1.0
    lines = gw_csv(data).splitlines()
    assert lines[0].startswith("spin,k1")
    assert {line.split(",")[0] for line in lines[1:]} == {"up", "down"}
    absorption = load_bse(where)
    assert absorption.direct_gap_ev == pytest.approx(data.qp_gap.direct_ev)
    assert absorption.binding_ev > 0
    run = load_exciton_run(where)
    weights = exciton_weights(run, 1, cfg)
    assert weights_csv(run, weights).splitlines()[0].startswith("spin,valence_band")

    from pwgui.cli.main import _print_exciton, _print_gw, build_parser

    _print_gw(where)
    assert "(spin up) to" in capsys.readouterr().out
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(cfg.qe_bin_dir))
    args = build_parser().parse_args(["workflow", "exciton", str(where)])
    assert _print_exciton(args, where) == 0
    assert "spin up" in capsys.readouterr().out


@posix
def test_spin_orbit(spin_workflow, cfg, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-soc-gw")))
    where = tmp_path / "wf"
    job = submit_workflow(spin_workflow("si-soc"), where, cfg, RunSpec())
    assert job.wait(timeout_s=90) == "done", job.info()
    data = load_gw(where)
    assert not data.notes
    assert data.energies.occupied == 8
    assert data.bands is not None
    assert data.bands.down is None
    assert gw_csv(data).startswith("k1,")
    assert load_bse(where).binding_ev > 0
