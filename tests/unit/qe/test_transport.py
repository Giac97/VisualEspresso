# SPDX-License-Identifier: GPL-3.0-or-later
"""BoltzTraP2 setup (M5 WP10): restrictions, command lines and the coefficient reader."""

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.transport import (
    TransportError,
    dft_directory,
    integrate_arguments,
    interpolate_arguments,
    nscf_for,
    read_condtens,
    read_transport,
    temperature_list,
    transport_issues,
)
from pwgui.core.structure.model import Structure
from pwgui.core.structure.symmetry import standardize
from pwgui.units import HA_EV, RY_EV

DATA = Path(__file__).parents[2] / "data"


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si(lib, structure=None, **options):
    s = structure or Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    options.setdefault("occupations", "fixed")
    return build_pw(s, {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, CalcOptions(**options))


def codes(issues) -> set[str]:
    return {i.code for i in issues}


def test_a_crystal_with_defaults_is_fine(lib) -> None:
    assert not codes(transport_issues(si(lib), PostOptions()))


def test_settings_are_checked(lib) -> None:
    calc = si(lib)
    assert "transport.temperature" in codes(
        transport_issues(calc, PostOptions(transport_temperatures=()))
    )
    assert "transport.temperature" in codes(
        transport_issues(calc, PostOptions(transport_temperatures=(0.0, 300.0)))
    )
    assert "transport.multiplier" in codes(
        transport_issues(calc, PostOptions(transport_multiplier=0.5))
    )
    assert "transport.window" in codes(transport_issues(calc, PostOptions(transport_window_ev=0)))
    assert "transport.kspacing" in codes(
        transport_issues(calc, PostOptions(transport_kspacing=0.0))
    )
    few = transport_issues(calc, PostOptions(transport_nbnd=4))
    assert codes(few) == {"transport.bands"}
    assert few[0].level == "warning"


def test_slabs_are_refused(lib) -> None:
    atoms = bulk("Si", "diamond", a=5.431, cubic=True).repeat((1, 1, 2))
    atoms.pbc = (True, True, False)
    slab = Structure.from_ase(atoms, label="Si")
    assert codes(transport_issues(si(lib, slab), PostOptions())) == {"transport.periodic"}


def test_the_nscf_run_keeps_symmetry(lib) -> None:
    nscf = nscf_for(si(lib), PostOptions(transport_kspacing=0.4))
    assert nscf.get("control", "calculation") == "nscf"
    assert nscf.get("system", "occupations") == "smearing"  # a Fermi level in the XML
    assert nscf.get("system", "nosym") is None  # BoltzTraP2 needs the irreducible mesh
    assert nscf.get("system", "nbnd") == 12  # occupied 4 + 8 empty
    assert nscf.kpoints.mesh == (6, 6, 6)  # 2π|b|/0.4 for the fcc primitive cell
    assert nscf_for(si(lib), PostOptions(transport_nbnd=20)).get("system", "nbnd") == 20


def turned(atoms, axis=(1.0, 2.0, 3.0), angle=37.0) -> Structure:
    atoms = atoms.copy()
    atoms.rotate(angle, axis, rotate_cell=True)
    return Structure.from_ase(atoms, label="Si")


CIF_CELL = Atoms(  # the primitive cell as a CIF gives it: a along x
    "Si2",
    cell=[3.84, 3.84, 3.84, 60, 60, 60],
    pbc=True,
    scaled_positions=[(0, 0, 0), (0.25, 0.25, 0.25)],
)


def test_a_turned_cell_is_refused(lib) -> None:
    """pw.x finds only symmetries along its own axes; BoltzTraP2 finds all of them and stops:
    "inconsistent sets of k points" (seen with QE 7.6 for this silicon)."""
    for s in (Structure.from_ase(CIF_CELL), turned(bulk("Si", "diamond", a=5.431))):
        assert codes(transport_issues(si(lib, s), PostOptions())) == {"transport.orientation"}
        # what the message advises
        assert not transport_issues(si(lib, standardize(s)), PostOptions())


def test_a_turned_cell_without_symmetry_is_fine(lib) -> None:
    atoms = bulk("Si", "diamond", a=5.431)
    atoms.positions[1] += (0.1, 0.03, 0.0)  # only the inversion is left
    assert not transport_issues(si(lib, turned(atoms)), PostOptions())


@pytest.mark.parametrize(
    "atoms",
    [
        bulk("Si", "diamond", a=5.431),
        bulk("Si", "diamond", a=5.431, cubic=True),
        bulk("Si", "hcp", a=3.8, c=6.3),
    ],
)
def test_the_usual_orientations_are_accepted(lib, atoms) -> None:
    assert not transport_issues(si(lib, Structure.from_ase(atoms)), PostOptions())


def test_command_lines(lib) -> None:
    nscf = si(lib)
    assert dft_directory(nscf, "tnscf") == "../tnscf/out/pwgui.save"
    post = PostOptions(transport_multiplier=8, transport_window_ev=2.0)
    args = interpolate_arguments("../tnscf/out/pwgui.save", post)
    assert args[:3] == ("interpolate", "-m", "8")
    window = 2.0 / HA_EV  # btp2 wants hartree relative to E_F
    assert float(args[args.index("-e") + 1]) == pytest.approx(-window, rel=1e-5)
    assert float(args[args.index("-E") + 1]) == pytest.approx(window, rel=1e-5)
    assert args[-3:] == ("-o", "interpolation.bt2", "../tnscf/out/pwgui.save")
    assert integrate_arguments(PostOptions(transport_temperatures=(300.0, 450.5))) == (
        "integrate",
        "interpolation.bt2",
        "300,450.5",
    )
    assert integrate_arguments(PostOptions(transport_scissor_ev=1.2))[:3] == (
        "integrate",
        "-s",
        "1.2",
    )
    assert temperature_list([100.0, 200.0]) == "100,200"  # a range would exclude its end


def test_read_a_real_run(post_run) -> None:
    result = read_transport(post_run("si-transport") / "btp2t")
    assert list(result.temperatures) == [300.0, 600.0]
    nt, nmu = result.n.shape
    assert nt == 2
    assert result.sigma.shape == result.seebeck.shape == result.kappa.shape == (nt, nmu, 3)
    # cubic: the three directions agree
    assert np.allclose(result.sigma[..., 0], result.sigma[..., 2], rtol=1e-6)
    i = result.neutral_index(0)
    assert abs(result.n[0, i]) < 0.05
    # neutrality lies in the gap (the SCF's E_F, a smeared level, sits close to it)
    assert 5.5 < result.mu_ry[i] * RY_EV < 7.5
    assert result.mu_ev(6.4)[i] == pytest.approx(result.mu_ry[i] * RY_EV - 6.4)
    # an intrinsic semiconductor: σ rises with T (the carriers are thermally excited)
    assert result.sigma[1, i, 0] > result.sigma[0, i, 0]


def test_unreadable_files(tmp_path) -> None:
    with pytest.raises(TransportError, match="cannot read"):
        read_condtens(tmp_path / "interpolation.condtens")
    (tmp_path / "interpolation.condtens").write_text("# a b c\n1 2 3\n4 5 6\n")
    with pytest.raises(TransportError, match="did btp2 finish"):
        read_condtens(tmp_path / "interpolation.condtens")
