# SPDX-License-Identifier: GPL-3.0-or-later
"""BSE setup and results (M6 WP8): restrictions, input, the spectrum and exciton readers."""

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from pwgui.core.qe import bse, gw
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.structure.model import Structure

DATA = Path(__file__).parents[2] / "data"


@pytest.fixture(scope="module")
def calc():
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()

    def make(structure=None):
        s = structure or Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
        options = CalcOptions(
            occupations="fixed", overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}}
        )
        return build_pw(s, {"Si": library.get("Si_ONCV_PBE-1.2.upf")}, options)

    return make


def test_settings_are_checked(calc) -> None:
    si = calc()
    assert not bse.bse_issues(si, PostOptions())
    for change, code in (
        ({"bse_valence": 0}, "bse.range"),
        ({"bse_conduction": 5}, "bse.range"),  # GW corrects four conduction bands
        ({"bse_valence": 3, "gw_valence": 2}, "bse.range"),
        ({"bse_solver": "magic"}, "bse.solver"),
        ({"bse_wmax_ev": 0.0}, "bse.energies"),
        ({"bse_broadening_ev": 0.0}, "bse.broadening"),
    ):
        issues = bse.bse_issues(si, PostOptions(**change))
        assert [(i.code, i.level) for i in issues] == [(code, "error")], change
    # more valence bands than there are: all of them
    assert not bse.bse_issues(si, PostOptions(bse_valence=9, gw_valence=9))


def test_large_matrices_get_a_warning(calc) -> None:
    dense = PostOptions(gw_kspacing=0.12)
    assert bse.matrix_size(calc(), PostOptions(gw_kspacing=0.7)) == 27 * 3 * 3
    assert bse.matrix_size(calc(), dense) > bse.LARGE_MATRIX
    assert [(i.code, i.level) for i in bse.bse_issues(calc(), dense)] == [("bse.size", "warning")]
    haydock = PostOptions(gw_kspacing=0.12, bse_solver="haydock")
    assert not bse.bse_issues(calc(), haydock)


def test_input(calc) -> None:
    post = PostOptions(gw_nbnd=20, gw_block_ry=3.0, gw_kspacing=0.7)
    text = bse.bse_text(calc(), post, "../gw/qp")
    lines = text.splitlines()
    assert 'KfnQPdb= "E < ../gw/qp/ndb.QP"' in lines
    assert lines[lines.index("% BSEBands") + 1] == "  2 | 7 |"
    assert 'BSSmod= "d"' in lines
    assert any(x.startswith("WRbsWF") for x in lines)
    assert "BEnSteps= 1001" in lines
    assert "CUTGeo" not in text
    haydock = bse.bse_text(calc(), PostOptions(bse_solver="haydock"), "../gw/qp")
    assert 'BSSmod= "h"' in haydock
    assert "WRbsWF" not in haydock


def test_the_screening_variables_repeat_the_gw_runs(calc) -> None:
    """Else Yambo silently computes the screening again."""
    a = 3.87
    slab = Structure.from_ase(
        Atoms(
            "Si2",
            scaled_positions=[(1 / 3, 2 / 3, 0.5), (2 / 3, 1 / 3, 0.53)],
            cell=[[a, 0, 0], [-a / 2, a * 3**0.5 / 2, 0], [0, 0, 15.0]],
            pbc=[True, True, False],
        )
    )
    post = PostOptions(gw_nbnd=20, gw_block_ry=3.0)
    names = ("RandQpts", "RandGvec", "CUTGeo", "Chimod", "NGsBlkXp", "PPAPntXp")
    for c in (calc(), calc(slab)):
        ours, theirs = bse.bse_text(c, post, "../gw/qp"), gw.gw_text(c, post)
        for name in names:
            pick = lambda text, name=name: [  # noqa: E731
                x for x in text.splitlines() if x.startswith(name)
            ]
            assert pick(ours) == pick(theirs), name
        for block in ("% BndsRnXp", "% LongDrXp"):
            assert ours.split(block)[1].split("%")[0] == theirs.split(block)[1].split("%")[0]
    assert 'CUTGeo= "slab z"' in ours
    assert ours.split("% BLongDir")[1].splitlines()[1].endswith("0.000000 |")  # in the plane


def test_job_directories_differ_from_their_steps() -> None:
    """Yambo does not find databases in ``../gw/gw``."""
    assert gw.JOB != "gw"
    assert bse.JOB != "bse"


SPECTRUM = """#    E[1] [eV]   Im(eps)  Re(eps)  Im(eps_o)  Re(eps_o)
 0.0  0.1  12.0  0.2  11.0  0.11  12.1
 0.1  5.0  10.0  0.3  11.5  5.01  10.1
"""


def test_spectrum(tmp_path) -> None:
    (tmp_path / "o-eh.eps_q1_haydock_bse").write_text(SPECTRUM)
    found = bse.read_spectrum(tmp_path)
    assert found.quantity == "epsilon"
    assert found.imaginary.tolist() == [0.1, 5.0]
    assert found.real_ip.tolist() == [11.0, 11.5]  # not Haydock's previous iteration
    (tmp_path / "o-eh.eps_q1_haydock_bse").rename(tmp_path / "o-eh.alpha_q1_diago_bse")
    assert bse.read_spectrum(tmp_path).quantity == "alpha"


def test_a_run_without_the_gw_energies_is_refused(tmp_path) -> None:
    """Yambo only warns, and gives the spectrum of the DFT energies."""
    (tmp_path / "o-eh.eps_q1_diago_bse").write_text(SPECTRUM)
    (tmp_path / "r-eh_bse").write_text(" [WARNING] I/O problems in reading QP database x\n")
    with pytest.raises(bse.BseError, match="DFT ones instead"):
        bse.read_spectrum(tmp_path)


def test_unreadable_spectra(tmp_path) -> None:
    with pytest.raises(bse.BseError, match="Did yambo finish"):
        bse.read_spectrum(tmp_path)
    for text, message in (
        ("# only a header\n", "no complete table"),
        (" 0.0 1.0\n", "expected 5 columns"),
        (" 0.0 1.0 x 1.0 1.0\n", "unreadable line"),
        (" 0.0 NaN 1.0 1.0 1.0\n", "no complete table"),
    ):
        (tmp_path / "o-eh.eps_q1_diago_bse").write_text(text)
        with pytest.raises(bse.BseError, match=message):
            bse.read_spectrum(tmp_path)


def test_excitons(tmp_path) -> None:
    with pytest.raises(bse.BseError, match="no list of excitons"):
        bse.read_excitons(tmp_path)
    (tmp_path / "o-sorted.exc_qpt1_E_sorted").write_text(
        "# E [ev] Strength Index\n 2.5 1.0 1\n 2.1 0.001 2\n 2.3 0.2 3\n"
    )
    found = bse.read_excitons(tmp_path)
    assert found.lowest == 2.1  # dark
    assert found.lowest_bright == 2.3
    dark = bse.Excitons(np.array([1.0]), np.array([0.0]))
    assert dark.lowest_bright is None
