# SPDX-License-Identifier: GPL-3.0-or-later
"""GW and BSE with spin polarization and spin–orbit coupling (M6 WP15). Real files: the ``hhe-gw``,
``hhe-exciton`` and ``si-soc-gw`` fixtures (Yambo 5.3.0)."""

import dataclasses

import numpy as np
import pytest

from pwgui.core.qe import bse, exciton, gw
from pwgui.core.qe.electronic import BandStructure, read_bands
from pwgui.core.qe.gw import GwError
from pwgui.core.qe.options import PostOptions

XML = "out/pwgui.save/data-file-schema.xml"
POST = PostOptions(gw_valence=2, gw_conduction=2, bse_valence=1, bse_conduction=2, gw_nbnd=30)


def codes(calc) -> set[str]:
    return {i.code for i in gw.gw_issues(calc, POST)}


# ---------------------------------------------------------------------- counting bands
def test_filled_bands_of_each_spin(spin_workflow) -> None:
    calc = spin_workflow("hhe").root
    assert gw.fixed_magnetization(calc) is None
    assert gw.filled(calc) == (2, 1)  # guessed from the starting moment
    assert gw.filled(gw.with_magnetization(calc, 1.0004)) == (2, 1)
    assert gw.filled(gw.with_magnetization(calc, -1.0)) == (1, 2)
    assert gw.filled(gw.with_magnetization(calc, 3.0)) == (3, 0)
    assert gw.filled(spin_workflow("hhe", tot_magnetization=1).root) == (2, 1)
    assert gw.filled(spin_workflow("si-soc").root) == (8,)  # one electron each


@pytest.mark.parametrize("total", [0.62, 0.0, 2.0])
def test_magnetizations_of_metals(spin_workflow, total) -> None:
    with pytest.raises(GwError, match="metal"):
        gw.with_magnetization(spin_workflow("hhe").root, total)


def test_issues(spin_workflow) -> None:
    assert codes(spin_workflow("hhe").root) == set()
    assert codes(spin_workflow("si-soc").root) == set()
    assert codes(spin_workflow("hhe", tot_magnetization=1).root) == set()
    assert codes(spin_workflow("hhe", tot_magnetization=2).root) == {"gw.magnetization"}
    assert codes(spin_workflow("hhe", tot_charge=0.5).root) == {"gw.metal"}


def test_windows_hold_the_bands_of_both_spins(spin_workflow) -> None:
    calc = spin_workflow("hhe").root
    assert gw.band_range(calc, POST) == (1, 4)
    assert bse.pair_bands(calc, POST) == (1, 4)
    points = np.prod(gw.mesh_for(calc, POST))
    assert bse.matrix_size(calc, POST) == points * (2 * 2 + 1 * 3)
    assert gw.edge_bands((2, 1)) == (1, 3)
    assert gw.edge_bands((3, 0)) == (1, 4)
    soc = spin_workflow("si-soc").root
    assert gw.band_range(soc, POST) == (5, 12)  # twice as many
    assert bse.pair_bands(soc, POST) == (7, 12)
    automatic = dataclasses.replace(POST, gw_nbnd=None)
    plain = dataclasses.replace(soc, parameters={"system": {"ecutwfc": 20.0}})
    assert gw.nbnd_for(soc, automatic) >= 2 * gw.nbnd_for(plain, automatic) - 1


def test_the_run_behind_yambo_has_one_fermi_energy(spin_workflow) -> None:
    fixed = spin_workflow("hhe", tot_magnetization=1).root
    system = gw.nscf_for(fixed, POST).params()["system"]
    assert "tot_magnetization" not in system  # p2y aborts on two
    assert system["occupations"] == "smearing"
    assert fixed.get("system", "occupations") == "fixed"
    assert gw.nscf_for(spin_workflow("si-soc").root, POST).get("system", "occupations") == "fixed"


# ---------------------------------------------------------------------- results
def nscf(post_run, case) -> tuple:
    steps = post_run(case)
    bands = read_bands(steps / "gwnscf" / XML)
    mesh = gw.read_mesh(steps / "gwnscf" / XML)
    return steps, bands, mesh


def test_a_ferromagnet(post_run) -> None:
    steps, bands, mesh = nscf(post_run, "hhe-gw")
    assert gw.filled_bands(bands) == (2, 1)
    table = gw.read_qp(steps / "gw")
    assert set(table.spin) == {0, 1}
    qp = gw.arrange_spins(table, bands.kpoints, bands, mesh)
    assert [c.occupied for c in qp.channels()] == [2, 1]
    # Yambo's zero is the Fermi level here; ours the highest valence band of both spins
    assert max(c.dft_ev[:, c.bands <= c.occupied].max() for c in qp.channels()) == 0.0
    assert qp.down.dft_ev[:, 0].max() < -5  # He 1s
    dft, found = qp.dft_gap(), qp.qp_gap()
    assert dft.gap_ev == pytest.approx(5.153, abs=2e-3)
    assert (dft.vbm_spin, dft.cbm_spin, dft.direct_spin) == (0, 1, 0)
    assert dft.direct_ev == pytest.approx(9.245, abs=2e-3)  # between bands of one spin
    assert found.gap_ev == pytest.approx(10.07, abs=0.02)
    assert found.direct_ev > found.gap_ev


def test_two_equal_fermi_energies_are_one(post_run, tmp_path) -> None:
    """pw.x's nscf run after an SCF with tot_magnetization writes them like this."""
    steps, bands, _ = nscf(post_run, "hhe-gw")
    text = (steps / "gwnscf" / XML).read_text()
    level = text.split("<fermi_energy>")[-1].split("</fermi_energy>")[0]
    one = f"<fermi_energy>{level}</fermi_energy>"

    def written(second: str) -> BandStructure:
        two = f"<two_fermi_energies>{level} {second}</two_fermi_energies>"
        (tmp_path / "x.xml").write_text(text.replace(one, two))
        return read_bands(tmp_path / "x.xml")

    assert written(level).fermi_ev == pytest.approx(bands.fermi_ev)
    assert gw.filled_bands(written(level)) == (2, 1)
    with pytest.raises(GwError, match="Fermi"):
        gw.filled_bands(written("0.3"))


def test_bands_without_a_common_gap(post_run) -> None:
    _, bands, _ = nscf(post_run, "hhe-gw")
    middle = float(np.median(bands.energies_ev[0][:, 1]))
    with pytest.raises(GwError, match="metal"):
        gw.filled_bands(dataclasses.replace(bands, fermi_ev=middle))


def test_tables_of_another_spin_treatment(post_run) -> None:
    steps, bands, mesh = nscf(post_run, "hhe-gw")
    table = dataclasses.replace(gw.read_qp(steps / "gw"), spin=None)
    with pytest.raises(GwError, match="spin"):
        gw.arrange_spins(table, bands.kpoints, bands, mesh)


def test_spin_orbit(post_run) -> None:
    steps, bands, mesh = nscf(post_run, "si-soc-gw")
    assert bands.noncollinear
    assert gw.filled_bands(bands) == (8,)
    qp = gw.arrange_spins(gw.read_qp(steps / "gw"), bands.kpoints, bands, mesh)
    assert qp.down is None
    assert list(qp.bands) == list(range(5, 13))
    # Kramers pairs, in DFT and with the corrections
    assert qp.dft_ev[:, ::2] == pytest.approx(qp.dft_ev[:, 1::2], abs=1e-4)
    assert qp.qp_ev[:, ::2] == pytest.approx(qp.qp_ev[:, 1::2], abs=0.03)
    # silicon's gap opens as without the coupling
    assert qp.qp_gap().direct_ev - qp.dft_gap().direct_ev == pytest.approx(0.57, abs=0.05)


def test_a_spin_without_electrons() -> None:
    bands = np.array([1, 2])
    up, down = np.array([[0.0, 6.0], [-1.0, 5.0]]), np.array([[3.0, 7.0], [4.0, 8.0]])
    gap = gw.spin_gap([(up, bands, 1), (down, bands, 0)])
    assert (gap.gap_ev, gap.vbm_spin, gap.cbm_spin) == (3.0, 0, 1)
    assert (gap.direct_ev, gap.direct_spin) == (6.0, 0)  # up to down is no vertical transition
    with pytest.raises(GwError, match="needs a valence"):
        gw.spin_gap([(down, bands, 0)])


def test_pairs_of_each_spin(post_run) -> None:
    path = post_run("hhe-exciton") / "weights" / "o-weights.exc_qpt1_weights_at_1"
    pairs = exciton.read_weights(path)
    assert set(pairs.spin) == {0, 1}
    assert pairs.share.sum() == pytest.approx(1.0)
    parts = [sum(pairs.by_band(False, s).values()) for s in (0, 1)]
    assert sum(parts) == pytest.approx(1.0)
    assert parts[0] > 0.9  # the lowest exciton is made of the hydrogen band, spin up
