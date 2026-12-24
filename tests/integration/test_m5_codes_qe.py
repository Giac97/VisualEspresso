# SPDX-License-Identifier: GPL-3.0-or-later
"""The codes of M5 WP7–WP10 with their real programs (qe marker, plus one per external code).

Si (norm-conserving LDA, ``Si.pz-vbc.UPF``) for Wannier90, epsilon.x, turbo_eels.x and BoltzTraP2;
NaCl (PAW, ``Na``/``Cl``) for Bader. Needs the programs on PATH (wannier90.x, pw2wannier90.x,
epsilon.x, turbo_*.x, ``bader``, ``btp2``: each test skips without its own) and
PWGUI_TEST_PSEUDO_DIR from ``tools/fetch_test_pseudos.py``. Numbers are pinned from the first
runs (QE 7.5, 2026-12-23).
"""

import os
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.recipes import plan_workflow

pytestmark = pytest.mark.qe

SI = "Si.pz-vbc.UPF"
NA = "Na.pbe-spn-kjpaw_psl.1.0.0.UPF"
CL = "Cl.pbe-n-kjpaw_psl.1.0.0.UPF"


def need(*programs: str) -> None:
    missing = [p for p in ("pw.x", *programs) if shutil.which(p) is None]
    if missing or not os.environ.get("PWGUI_TEST_PSEUDO_DIR"):
        pytest.skip(f"needs {', '.join(missing) or 'PWGUI_TEST_PSEUDO_DIR'}")


def pseudo(name: str):
    lib = PseudoLibrary([Path(os.environ["PWGUI_TEST_PSEUDO_DIR"])])
    lib.refresh()
    try:
        return lib.get(name)
    except Exception:
        pytest.skip(f"{name} not in PWGUI_TEST_PSEUDO_DIR")


def config() -> Config:
    def where(program: str) -> Path | None:
        found = shutil.which(program)
        return Path(found).parent if found else None

    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    return Config(
        qe_bin_dir=where("pw.x"),
        mpirun=mpirun,
        wannier90_bin_dir=where("wannier90.x"),
        bader_bin_dir=where("bader"),
        boltztrap2_bin_dir=where("btp2"),
    )


def run(workflow, tmp_path, timeout_s: float = 800.0):
    mpirun = os.environ.get("PWGUI_TEST_MPIRUN")
    job = submit_workflow(workflow, tmp_path / "wf", config(), RunSpec(nprocs=2 if mpirun else 1))
    assert job.wait(timeout_s=timeout_s) == "done", job.status()
    _, check = check_workflow(tmp_path / "wf")
    assert check is not None
    return check


def silicon(**options) -> tuple:
    s = Structure.from_ase(bulk("Si", "diamond", a=5.43), label="Si")
    options.setdefault("precision", "low")
    options.setdefault("occupations", "fixed")
    options.setdefault("overrides", {"system": {"ecutwfc": 20.0}})
    return s, {"Si": pseudo(SI)}, CalcOptions(**options)


@pytest.mark.wannier90
def test_si_wannier_bands_follow_dft(tmp_path) -> None:
    from pwgui.core.workflow.wannier_data import load_wannier

    need("wannier90.x", "pw2wannier90.x")
    s, pseudos, options = silicon()
    calc = build_pw(s, pseudos, options)
    post = PostOptions(wannier_mode="erfc", wannier_num_wann=8, wannier_kspacing=0.35)
    check = run(plan_workflow(calc, ["wannier"], post), tmp_path)
    assert check.outcomes["w90"].analysis_error is None
    data = load_wannier(tmp_path / "wf")
    assert data.arrays is not None
    assert len(data.spreads) == 8
    assert data.deviation is not None, data.deviation_error
    print("wannier deviation", data.deviation, "spreads", data.spreads)
    # The projectability fit freezes 6 bands (to 7.3 eV: the valence bands and the lowest
    # conduction states that are still atomic): max 0.30 eV, rms 0.027 eV on this mesh, 0.28 and
    # 0.020 at 0.25 Å⁻¹. Freezing only the valence bands (dis_froz_max at the VBM) gives 0.08 eV.
    assert data.deviation.bands == 6
    assert data.deviation.max_ev < 0.4
    assert data.deviation.rms_ev < 0.05


@pytest.mark.parametrize("what", ["epsilon", "eels"])
def test_si_optical_spectra(tmp_path, what) -> None:
    need("epsilon.x" if what == "epsilon" else "turbo_eels.x", "turbo_spectrum.x")
    s, pseudos, options = silicon()
    calc = build_pw(s, pseudos, options)
    if what == "epsilon":
        from pwgui.core.workflow.optics_data import load_optics

        post = PostOptions(optics_kspacing=0.25, optics_wmax_ev=15.0, optics_nw=150)
        run(plan_workflow(calc, ["optics"], post), tmp_path)
        data = load_optics(tmp_path / "wf")
        assert data.eps1 is not None
        assert data.eps2 is not None
        assert data.energies_ev is not None
        static = float(data.eps1[0].mean())
        onset = float(data.energies_ev[np.argmax(data.eps2[:, 0] > 0.05 * data.eps2[:, 0].max())])
        print("epsilon static", static, "onset", onset)
        # at this mesh; since 7.6 epsilon.x includes the pseudopotential's non-local terms
        out = (tmp_path / "wf" / "steps" / "epsilon" / "epsilon.out").read_text()
        old = re.search(r"v\.7\.[0-5]\b", out) is not None
        assert static == pytest.approx(16.8 if old else 14.37, abs=0.3)
        assert bool(data.note) == ("v.7.6 " in out)  # its factor of 4 is taken out
        assert 2.0 < onset < 3.2  # ε₂ starts near the direct gap (about 2.5 eV in LDA)
    else:
        from pwgui.core.workflow.tddfpt_data import load_tddfpt

        s, pseudos, options = silicon(kspacing=0.3)
        calc = build_pw(s, pseudos, options)

        post = PostOptions(tddfpt_itermax=100, tddfpt_wmax_ev=30.0, tddfpt_step_ev=0.1)
        run(plan_workflow(calc, ["eels"], post), tmp_path)
        data = load_tddfpt(tmp_path / "wf")
        assert data.loss is not None
        assert data.energies_ev is not None
        # the bulk plasmon: the loss maximum below the E2 interband feature that rises at
        # 20 eV in this LDA run (Re ε crosses zero at 15.2 eV; experiment 16.7 eV)
        window = (data.energies_ev > 10.0) & (data.energies_ev < 18.0)
        peak = float(data.energies_ev[window][int(np.argmax(data.loss[window]))])
        print("plasmon", peak)
        assert 14.0 < peak < 18.0


@pytest.mark.bader
def test_nacl_bader_charges(tmp_path) -> None:
    from pwgui.core.workflow.bader_data import load_bader

    need("bader", "pp.x")
    s = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64), label="NaCl")
    options = CalcOptions(
        precision="low",
        occupations="fixed",
        overrides={"system": {"ecutwfc": 35.0, "ecutrho": 840.0}},
    )
    calc = build_pw(s, {"Na": pseudo(NA), "Cl": pseudo(CL)}, options)
    run(plan_workflow(calc, ["bader"]), tmp_path)
    data = load_bader(tmp_path / "wf")
    assert data.net is not None
    print("bader", data.net, data.grid_error)
    assert not data.coarse
    assert 0.7 < data.net[0] < 1.0  # Na gives its electron away (+0.83 here)
    assert -1.0 < data.net[1] < -0.7  # Cl takes it (−0.91)
    assert data.net.sum() == pytest.approx(0.0, abs=0.1)  # the grid error, 0.5 %


@pytest.mark.boltztrap2
def test_si_seebeck_sign_follows_the_doping_side(tmp_path) -> None:
    from pwgui.core.workflow.transport_data import load_transport

    need("btp2")
    s, pseudos, options = silicon()
    calc = build_pw(s, pseudos, options)
    post = PostOptions(transport_kspacing=0.3, transport_temperatures=(300.0,))
    run(plan_workflow(calc, ["transport"], post), tmp_path)
    data = load_transport(tmp_path / "wf")
    assert data.n is not None
    assert data.seebeck is not None
    assert data.mu_ev is not None
    n, s_mean = data.n[0], data.seebeck[0].mean(axis=1)
    holes = np.argmin(np.abs(n - 0.01))  # a little p-type doping
    electrons = np.argmin(np.abs(n + 0.01))
    print("S holes", s_mean[holes], "electrons", s_mean[electrons])
    assert s_mean[holes] > 0
    assert s_mean[electrons] < 0
