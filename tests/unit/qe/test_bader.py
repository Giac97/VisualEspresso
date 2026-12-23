# SPDX-License-Identifier: GPL-3.0-or-later
"""Bader charges (M5 WP9): restrictions, the command line and ACF.dat."""

from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.core.qe.bader import (
    BaderError,
    bader_arguments,
    bader_issues,
    read_acf,
    summary,
    uses_all_electron,
    valence_electrons,
)
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.structure.model import Structure

DATA = Path(__file__).parents[2] / "data"


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si(lib, pseudo, **overrides):
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    options = CalcOptions(occupations="fixed", overrides={"system": overrides}, **{})
    return build_pw(s, {"Si": lib.get(pseudo)}, options)


PAW = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
NC = "Si_ONCV_PBE-1.2.upf"


def codes(issues) -> set[str]:
    return {i.code for i in issues}


def test_partition_density_follows_the_pseudopotentials(lib) -> None:
    assert uses_all_electron(si(lib, PAW))
    assert not uses_all_electron(si(lib, NC))
    assert valence_electrons(si(lib, NC)) == [4.0, 4.0]


def test_paw_needs_a_dense_grid(lib) -> None:
    coarse = bader_issues(si(lib, PAW, ecutwfc=20.0, ecutrho=80.0), PostOptions())
    assert codes(coarse) == {"bader.grid"}
    assert "320" in next(i.message for i in coarse if i.code == "bader.grid")
    assert not codes(bader_issues(si(lib, PAW, ecutwfc=20.0, ecutrho=320.0), PostOptions()))


def test_other_files_use_the_valence_density(lib) -> None:
    issues = bader_issues(si(lib, NC), PostOptions())
    assert codes(issues) == {"bader.core"}
    assert issues[0].level == "warning"


def test_settings_and_spin(lib) -> None:
    calc = si(lib, NC, ecutwfc=20.0)
    assert "bader.method" in codes(bader_issues(calc, PostOptions(bader_method="x")))  # type: ignore[arg-type]
    assert "bader.vacuum" in codes(bader_issues(calc, PostOptions(bader_vacuum="x")))  # type: ignore[arg-type]
    noncollinear = si(lib, NC, noncolin=True)
    assert "bader.noncollinear" in codes(bader_issues(noncollinear, PostOptions()))


def test_command_line() -> None:
    assert bader_arguments("a.cube", "b.cube", PostOptions()) == (
        "a.cube",
        "-ref",
        "b.cube",
        "-b",
        "neargrid",
        "-vac",
        "off",
    )
    # explicit: bader's own default is off, so "auto" without a flag would do nothing
    assert bader_arguments(
        "a.cube", None, PostOptions(bader_vacuum="auto", bader_method="weight")
    ) == ("a.cube", "-b", "weight", "-vac", "auto")


def test_read_a_real_run(post_run) -> None:
    result = read_acf(post_run("na2o-bader") / "bader" / "ACF.dat")
    assert len(result.charge) == 3
    assert result.electrons == pytest.approx(24.0259)
    assert result.vacuum_volume == 0.0
    # ACF.dat of a cube file is in bohr: the basins fill the cell, a³/4 in Å³
    assert result.volume.sum() == pytest.approx(5.55**3 / 4, rel=1e-3)
    assert result.positions[0] == pytest.approx([5.55 / 4] * 3, abs=1e-3)  # Na in antifluorite
    assert result.min_distance.max() < 2.0
    valence = [9.0, 9.0, 6.0]  # Na (2s2p3s) twice, O
    net = result.net(valence)
    assert min(net[0], net[1]) > 0.5  # Na is a cation
    assert net[2] < -1.0  # O is an anion
    assert net.sum() == pytest.approx(-0.0259, abs=1e-4)  # the grid's electron error
    assert abs(result.electron_error(valence)) < 0.005
    data = summary(result, valence, ["Na", "Na", "O"])
    assert data["kinds"] == ["Na", "Na", "O"]
    assert np.allclose(data["net"], net)
    with pytest.raises(BaderError, match="3 Bader basins but 2 atoms"):
        result.net([9.0, 6.0])


def test_unreadable_files(tmp_path) -> None:
    with pytest.raises(BaderError, match="cannot read"):
        read_acf(tmp_path / "ACF.dat")
    (tmp_path / "ACF.dat").write_text(" #  X Y Z\n")
    with pytest.raises(BaderError, match="did bader finish"):
        read_acf(tmp_path / "ACF.dat")


def test_a_charged_cell_is_not_a_coarse_grid() -> None:
    from pwgui.core.workflow.bader_data import BaderData

    valence = np.array([9.0, 9.0, 6.0])
    ion = BaderData("x", "bader", "done", True, valence=valence, electrons=23.0, tot_charge=1.0)
    assert ion.grid_error == pytest.approx(0.0)
    assert not ion.coarse
    assert BaderData(
        "x", "bader", "done", True, valence=valence, electrons=23.0
    ).coarse  # neutral: one is missing
