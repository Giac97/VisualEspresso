# SPDX-License-Identifier: GPL-3.0-or-later
"""hp.x (M5 WP5): the SCF it needs, its refusals (QE 7.5 hp_readin.f90, hp_init.f90), its input
and its U table."""

import dataclasses
import shutil
from pathlib import Path

import numpy as np
import pytest

from pwgui.core.qe.hp import (
    SCF_CONV_THR_RY,
    SEED_U_EV,
    HpOutputError,
    HubbardResult,
    default_manifolds,
    hp_issues,
    hp_parameters,
    hp_root,
    hubbard_first,
    parse_hubbard_parameters,
    q_mesh,
    read_hubbard_parameters,
    seeded,
)
from pwgui.core.qe.kpoints import KGamma
from pwgui.core.qe.post import NamelistInput
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import HubbardSpec
from pwgui.core.structure.model import Structure
from tests.unit.qe.test_pw_input import GOLDEN, cases

DATA = Path(__file__).parents[2] / "data" / "qe" / "hp"

#: QE's HP/examples/example02/reference/NiO.Hubbard_parameters.dat (before QE printed the
#: manifold): the two Ni kinds of the AFM cell are equivalent and merged into one new type
NIO_OLD = """
  =-------------------------------------------------------------------=

                           Hubbard U parameters:

       site n.  type  label  spin  new_type  new_label  Hubbard U (eV)
         1        1    Ni1     1      1         Ni1        7.9401
         2        2    Ni2    -1      1         Ni1        7.9401

  =-------------------------------------------------------------------=


          chi0 matrix :
   -0.437590    0.001934    0.001279    0.062800
"""


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([GOLDEN.parent / "pseudos"])
    library.refresh()
    return library


@pytest.fixture
def feo(lib):
    """AFM FeO, U = 4.3 eV on Fe1 and Fe2, with Fe and O interleaved."""
    return cases(lib)["feo-afm"]


def codes(calc) -> set[str]:
    return {i.code for i in hp_issues(calc)}


# ---------------------------------------------------------------------- the U table
def test_parse_a_qe_7_5_table(tmp_path) -> None:
    shutil.copy(DATA / "fe-bcc.Hubbard_parameters.dat", tmp_path / "pwgui.Hubbard_parameters.dat")
    result = read_hubbard_parameters(tmp_path)  # real hp.x 7.5 output (bcc Fe, 2×2×2)
    (site,) = result.sites
    assert (site.site, site.kind, site.spin, site.new_kind, site.manifold) == (
        1,
        "Fe",
        1,
        "Fe",
        "3d",
    )
    assert site.u_ev == pytest.approx(5.3578)
    assert result.u_by_kind() == {"Fe": pytest.approx(5.3578)}
    assert result.split_kinds() == []


def test_parse_the_older_table_without_manifolds() -> None:
    result = parse_hubbard_parameters(NIO_OLD)
    assert [(s.kind, s.spin, s.new_kind, s.manifold) for s in result.sites] == [
        ("Ni1", 1, "Ni1", None),
        ("Ni2", -1, "Ni1", None),
    ]
    assert result.u_by_kind() == {"Ni1": pytest.approx(7.9401), "Ni2": pytest.approx(7.9401)}


def test_split_kinds_and_the_card() -> None:
    text = NIO_OLD.replace(
        "2        2    Ni2    -1      1         Ni1        7.9401",
        "2        2    Ni2    -1      2         Ni2        6.5000",
    ).replace(
        "1        1    Ni1     1      1         Ni1        7.9401",
        "1        1    Ni1     1      1         Ni1        7.9401\n"
        "         3        1    Ni1     1      3         Ni3        7.0000",
    )
    result = parse_hubbard_parameters(text)
    assert result.u_by_kind() == {"Ni1": pytest.approx(7.47005), "Ni2": pytest.approx(6.5)}
    assert result.split_kinds() == ["Ni1"]
    spec = HubbardSpec("ortho-atomic", {("Ni1", "3d"): 1e-4, ("Ni2", "3d"): 0.0, ("O", "2p"): 1})
    assert result.hubbard(spec).u == {("Ni1", "3d"): 7.47, ("Ni2", "3d"): 6.5, ("O", "2p"): 1}
    assert HubbardResult.from_json(result.to_json()) == result


@pytest.mark.parametrize(
    "text",
    ["JOB DONE", "Hubbard U parameters:\n\n  site n. ... Hubbard U (eV)\n\n  =----="],
    ids=["no table", "empty table"],
)
def test_parse_errors(text) -> None:
    with pytest.raises(HpOutputError):
        parse_hubbard_parameters(text)


def test_read_needs_one_file(tmp_path) -> None:
    with pytest.raises(HpOutputError, match="no"):
        read_hubbard_parameters(tmp_path)


# ---------------------------------------------------------------------- the SCF below hp.x
def test_hubbard_atoms_first(feo) -> None:
    s = hubbard_first(feo.structure, {"Fe1", "Fe2"})
    assert s.kinds == ("Fe1", "Fe2", "Fe2", "Fe1", "O", "O", "O", "O")
    assert s.provenance == {"parent": feo.structure.id, "op": "hubbard_atoms_first"}
    np.testing.assert_allclose(s.magmoms, [4, -4, -4, 4, 0, 0, 0, 0])
    assert sorted(map(tuple, np.round(s.positions, 6))) == sorted(
        map(tuple, np.round(feo.structure.positions, 6))
    )
    assert hubbard_first(s, {"Fe1", "Fe2"}) is s


def test_with_order_checks_the_permutation(feo) -> None:
    with pytest.raises(Exception, match="not an order"):
        feo.structure.with_order([0, 0, 1, 2, 3, 4, 5, 6])


def test_seeded() -> None:
    spec = HubbardSpec("atomic", {("Fe1", "3d"): 0.0, ("Fe2", "3d"): 4.3})
    assert seeded(spec) == HubbardSpec("atomic", {("Fe1", "3d"): SEED_U_EV, ("Fe2", "3d"): 4.3})


def test_hp_root(feo) -> None:
    feo = dataclasses.replace(feo, hubbard=HubbardSpec(u={("Fe1", "3d"): 0, ("Fe2", "3d"): 0}))
    assert codes(feo) == {"hp.no_hubbard"}
    root = hp_root(feo)
    assert root.structure.kinds[:4] == ("Fe1", "Fe2", "Fe2", "Fe1")
    assert root.get("electrons", "conv_thr") == SCF_CONV_THR_RY
    assert root.hubbard.u == {("Fe1", "3d"): SEED_U_EV, ("Fe2", "3d"): SEED_U_EV}
    assert codes(root) == set()
    assert "U Fe1-3d 0.0001" in root.to_text()
    tighter = dataclasses.replace(root, parameters={"electrons": {"conv_thr": 1e-12}})
    assert hp_root(tighter).get("electrons", "conv_thr") == 1e-12
    plain = dataclasses.replace(feo, hubbard=None)  # no card: the d manifolds
    assert hp_root(plain).hubbard == HubbardSpec(
        "ortho-atomic", {("Fe1", "3d"): SEED_U_EV, ("Fe2", "3d"): SEED_U_EV}
    )


def test_default_manifolds(feo, lib) -> None:
    assert default_manifolds(feo.structure) == {("Fe1", "3d"): 0.0, ("Fe2", "3d"): 0.0}
    si = cases(lib)["si-paw"]
    assert default_manifolds(si.structure) == {}
    assert hp_root(si) is si  # nothing to compute U for: hp_issues says why
    assert {i.code for i in hp_issues(si)} == {"hp.no_hubbard"}


def test_q_mesh() -> None:
    a = 4.17  # QE's NiO example: an fcc-like rhombohedral AFM cell
    cell = a * np.array([[1, 0.5, 0.5], [0.5, 1, 0.5], [0.5, 0.5, 1]])
    nio = Structure(cell, np.array([[0, 0, 0], [a / 2, a / 2, 0]]), np.array([28, 28]))
    assert q_mesh(nio) == (3, 3, 3)
    assert q_mesh(nio, 1.3) == (2, 2, 2)  # QE's 2×2×2
    params = hp_parameters(nio, 1.3, 1e-8)
    assert params == {"inputhp": {"nq1": 2, "nq2": 2, "nq3": 2, "conv_thr_chi": 1e-8}}


def test_hp_input(feo) -> None:
    root = hp_root(feo)
    inp = NamelistInput("hp", hp_parameters(root.structure), parent=root)
    assert inp.validate() == []
    text = inp.to_text()
    assert text.startswith("&INPUTHP\n")
    assert "  prefix = 'pwgui'\n  outdir = './out'\n" in text
    assert "nq1 = 2\n  nq2 = 2\n  nq3 = 2\n" in text  # the 8-atom cubic cell, 1.0 Å⁻¹
    assert "conv_thr_chi = 1.0d-6" in text
    assert inp.output_files() == {}
    assert {i.code for i in NamelistInput("hp", {}, parent=feo).validate()} == {"hp.order"}


# ---------------------------------------------------------------------- hp.x's refusals
def _with(calc, **system):
    params = {n: dict(v) for n, v in calc.params().items()}
    params["system"].update(system)
    return dataclasses.replace(calc, parameters=params)


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda c: dataclasses.replace(c, hubbard=None), "hp.no_hubbard"),
        (
            lambda c: dataclasses.replace(c, hubbard=HubbardSpec("wf", c.hubbard.u)),
            "hp.projector",
        ),
        (
            lambda c: dataclasses.replace(
                c, hubbard=HubbardSpec(u={**c.hubbard.u, ("Fe1", "3p-3s"): 1.0})
            ),
            "hp.two_channels",
        ),
        (lambda c: _with(c, occupations="tetrahedra_opt"), "hp.tetrahedra"),
        (lambda c: _with(c, occupations="from_input"), "hp.occupations"),
        (lambda c: dataclasses.replace(c, kpoints=KGamma()), "hp.gamma"),
        (lambda c: _with(c, input_dft="pbe0"), "hp.hybrid"),
        (lambda c: _with(c, input_dft="r2scan"), "hp.meta_gga"),
        (lambda c: _with(c, constrained_magnetization="total"), "hp.constrained"),
        (lambda c: _with(c, assume_isolated="2D"), "hp.cutoff_2d"),
    ],
)
def test_hp_refusals(feo, change, code) -> None:
    root = hp_root(feo)
    assert codes(root) == set()
    assert code in codes(change(root))


def test_hp_accepts_its_projectors_and_semilocal_functionals(feo) -> None:
    root = hp_root(feo)
    for projector in ("atomic", "ortho-atomic"):
        assert (
            codes(dataclasses.replace(root, hubbard=HubbardSpec(projector, root.hubbard.u)))
            == set()
        )
    assert codes(_with(root, input_dft="pbesol", occupations="fixed")) == set()
