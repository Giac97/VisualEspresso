# SPDX-License-Identifier: GPL-3.0-or-later
"""One positive and one negative case per validation rule, asserting on ``Issue.code``."""

import dataclasses
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from pwgui.core.qe.kpoints import KGamma, KList, KMesh
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import HubbardSpec, PwCalculation
from pwgui.core.qe.validate import Issue, has_errors
from pwgui.core.structure.model import Structure

Mutation = Callable[[PwCalculation], PwCalculation]


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([Path(__file__).parents[2] / "data" / "pseudos"])
    library.refresh()
    return library


@pytest.fixture
def base(lib) -> PwCalculation:
    """Si PAW SCF with default settings: no issues at all."""
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    return PwCalculation.default_scf(s, {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")})


def codes(calc: PwCalculation) -> set[str]:
    return {i.code for i in calc.validate()}


def with_params(calc: PwCalculation, namelist: str, **values) -> PwCalculation:
    params = calc.params()
    params.setdefault(namelist, {}).update(values)
    return dataclasses.replace(calc, parameters=params)


def without(calc: PwCalculation, namelist: str, name: str) -> PwCalculation:
    params = calc.params()
    params[namelist].pop(name)
    return dataclasses.replace(calc, parameters=params)


def test_base_is_clean(base) -> None:
    assert base.validate() == []
    assert not has_errors([])


def test_issue_str_has_prefix() -> None:
    issue = Issue("warning", "x.y", "Something.", "system.ecutwfc")
    assert str(issue) == "Warning: Something. [system.ecutwfc]"


# (code, positive mutation, negative mutation: a near miss that must not trigger it)
CASES: list[tuple[str, Mutation, Mutation]] = [
    (
        "schema.unknown_namelist",
        lambda c: with_params(c, "systm", ecutwfc=40.0),
        lambda c: with_params(c, "SYSTEM", ecutwfc=44.0),
    ),
    (
        "schema.namelist_not_read",
        lambda c: with_params(c, "ions", ion_dynamics="bfgs"),
        lambda c: with_params(
            with_params(c, "control", calculation="relax"), "ions", ion_dynamics="bfgs"
        ),
    ),
    (
        "schema.bad_name",
        lambda c: with_params(c, "system", **{"ecut wfc": 1.0}),
        lambda c: with_params(c, "system", **{"starting_charge(1)": 0.0}),
    ),
    (
        "schema.managed",
        lambda c: with_params(c, "system", nat=2),
        lambda c: with_params(c, "system", nbnd=8),
    ),
    (
        "schema.managed",
        lambda c: with_params(c, "control", pseudo_dir="/tmp"),
        lambda c: with_params(c, "control", outdir="/tmp"),
    ),
    (
        "schema.unknown_var",
        lambda c: with_params(c, "system", ecutwf=40.0),
        lambda c: with_params(c, "system", ecutfock=100.0),
    ),
    (
        "schema.unknown_var",  # right name, wrong namelist
        lambda c: with_params(c, "control", ecutwfc=40.0),
        lambda c: c,
    ),
    (
        "schema.not_array",
        lambda c: with_params(c, "system", **{"nbnd(1)": 8}),
        lambda c: with_params(c, "system", nbnd=8),
    ),
    (
        "schema.missing_index",
        lambda c: with_params(c, "system", starting_charge=0.1),
        lambda c: with_params(c, "system", **{"starting_charge(1)": 0.1}),
    ),
    (
        "schema.index",
        lambda c: with_params(c, "system", **{"starting_charge(2)": 0.1}),  # ntyp = 1
        lambda c: with_params(c, "system", **{"starting_charge(1)": 0.1}),
    ),
    (
        "schema.index",
        lambda c: with_params(c, "electrons", **{"efield_cart(4)": 0.1}),
        lambda c: with_params(c, "electrons", **{"efield_cart(3)": 0.1}),
    ),
    (
        "schema.type",
        lambda c: with_params(c, "system", nbnd=8.5),
        lambda c: with_params(c, "system", ecutwfc=44),  # int is fine for REAL
    ),
    (
        "schema.type",
        lambda c: with_params(c, "control", tprnfor="yes"),
        lambda c: with_params(c, "control", tprnfor=False),
    ),
    (
        "schema.option",
        lambda c: with_params(c, "system", smearing="cold-ish"),
        lambda c: with_params(c, "system", smearing="cold"),  # documented alias
    ),
    (
        "schema.per_kind_var",
        lambda c: dataclasses.replace(c, per_kind={"ecutwfc": {"Si": 1.0}}),
        lambda c: dataclasses.replace(c, per_kind={"starting_charge": {"Si": 0.1}}),
    ),
    (
        "schema.per_kind_duplicate",
        lambda c: with_params(
            dataclasses.replace(c, per_kind={"starting_charge": {"Si": 0.1}}),
            "system",
            **{"starting_charge(1)": 0.1},
        ),
        lambda c: dataclasses.replace(c, per_kind={"starting_charge": {"Si": 0.1}}),
    ),
    (
        "kind.unknown",
        lambda c: dataclasses.replace(c, per_kind={"starting_charge": {"Ge": 0.1}}),
        lambda c: dataclasses.replace(c, per_kind={"starting_charge": {"Si": 0.1}}),
    ),
    (
        "kind.unknown",
        lambda c: dataclasses.replace(c, hubbard=HubbardSpec(u={("Fe", "3d"): 4.0})),
        lambda c: dataclasses.replace(c, hubbard=HubbardSpec(u={("Si", "3p"): 1.0})),
    ),
    (
        "hubbard.manifold",
        lambda c: dataclasses.replace(c, hubbard=HubbardSpec(u={("Si", "3x"): 1.0})),
        lambda c: dataclasses.replace(
            c, hubbard=HubbardSpec(u={("Si", "3p"): 1.0, ("Si", "3p-3s"): 0.5})
        ),
    ),
    (
        "hubbard.manifold",  # two manifolds only on a second U line of the kind
        lambda c: dataclasses.replace(c, hubbard=HubbardSpec(u={("Si", "3p-3s"): 1.0})),
        lambda c: dataclasses.replace(c, hubbard=HubbardSpec(u={("Si", "3s"): 1.0})),
    ),
    (
        "cutoff.ecutwfc_missing",
        lambda c: without(c, "system", "ecutwfc"),
        lambda c: without(c, "system", "ecutrho"),
    ),
    (
        "cutoff.ecutrho_too_small",
        lambda c: with_params(c, "system", ecutrho=175.0),
        lambda c: with_params(c, "system", ecutrho=176.0),
    ),
    (
        "cutoff.below_suggestion",
        lambda c: with_params(c, "system", ecutwfc=35.0, ecutrho=140.0),
        lambda c: with_params(c, "system", ecutwfc=43.5, ecutrho=175.0),  # rounding slack
    ),
    (
        "smearing.no_degauss",
        lambda c: without(c, "system", "degauss"),
        lambda c: without(with_params(c, "system", occupations="fixed"), "system", "degauss"),
    ),
    (
        "magnetism.no_starting_moment",
        lambda c: with_params(c, "system", nspin=2),
        lambda c: with_params(c, "system", nspin=2, tot_magnetization=0.0),
    ),
    (
        "magnetism.no_starting_moment",
        lambda c: dataclasses.replace(
            with_params(c, "system", nspin=2), per_kind={"starting_magnetization": {"Si": 0.0}}
        ),
        lambda c: dataclasses.replace(
            with_params(c, "system", nspin=2), per_kind={"starting_magnetization": {"Si": 0.2}}
        ),
    ),
    (
        "pseudo.missing",
        lambda c: dataclasses.replace(c, pseudos={}),
        lambda c: c,
    ),
]


@pytest.mark.parametrize(("code", "positive", "negative"), CASES, ids=[c[0] for c in CASES])
def test_rule(base, code, positive, negative) -> None:
    hit = positive(base)
    issues = [i for i in hit.validate() if i.code == code]
    assert issues, f"{code} not reported"
    assert all(i.message.endswith((".", "?")) for i in issues)
    assert code not in codes(negative(base))


def test_pseudo_element_mismatch(base, lib) -> None:
    na = lib.get("Na.pbe-spn-kjpaw_psl.1.0.0.UPF")
    assert "pseudo.element_mismatch" in codes(dataclasses.replace(base, pseudos={"Si": na}))
    assert "pseudo.element_mismatch" not in codes(base)


def _nasi(lib, si_name: str) -> PwCalculation:
    atoms = Atoms("NaSi", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], cell=[3, 3, 3], pbc=True)
    return PwCalculation.default_scf(
        Structure.from_ase(atoms),
        {"Na": lib.get("Na.pbe-spn-kjpaw_psl.1.0.0.UPF"), "Si": lib.get(si_name)},
    )


def test_pseudo_mixed_functional(lib) -> None:
    mixed = _nasi(lib, "Si.pbe-n-kjpaw_psl.1.0.0.UPF")
    o = lib.get("O.pz-us-v1.UPF")
    atoms = Atoms("NaO", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], cell=[3, 3, 3], pbc=True)
    lda_pbe = PwCalculation.default_scf(
        Structure.from_ase(atoms), {"Na": lib.get("Na.pbe-spn-kjpaw_psl.1.0.0.UPF"), "O": o}
    )
    assert "pseudo.mixed_functional" in codes(lda_pbe)
    assert "pseudo.mixed_functional" not in codes(mixed)


def test_pseudo_functional_vs_input_dft(base) -> None:
    assert "pseudo.functional_vs_input_dft" in codes(
        with_params(base, "system", input_dft="PBEsol")
    )
    assert "pseudo.functional_vs_input_dft" not in codes(
        with_params(base, "system", input_dft="pbe")
    )


def _si_nc(lib) -> PwCalculation:
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    return PwCalculation.default_scf(s, {"Si": lib.get("Si_ONCV_PBE-1.2.upf")})


@pytest.mark.parametrize("dft", ["pbe0", "HSE", "gaupbe", "pbe-ah"])
def test_pseudo_hybrid_on_parent(lib, dft) -> None:
    """PBE files under a PBE-based hybrid: standard practice, a note rather than a warning."""
    calc = with_params(_si_nc(lib), "system", input_dft=dft)
    found = {i.code: i.level for i in calc.validate()}
    assert found.get("pseudo.hybrid_on_parent") == "info"
    assert "pseudo.functional_vs_input_dft" not in found
    assert "pseudo.hybrid_on_parent" not in codes(_si_nc(lib))  # no hybrid, no note


def test_pseudo_hybrid_on_other_parent_still_warns(lib) -> None:
    calc = with_params(_si_nc(lib), "system", input_dft="b3lyp")  # BLYP-based, PBE files
    issues = {i.code: i for i in calc.validate()}
    assert issues["pseudo.functional_vs_input_dft"].level == "warning"
    assert "BLYP" in issues["pseudo.functional_vs_input_dft"].message
    assert "pseudo.hybrid_on_parent" not in issues


def test_pseudo_hybrid_uspp(base, lib) -> None:
    assert "pseudo.hybrid_uspp" in codes(with_params(base, "system", input_dft="pbe0"))  # PAW
    assert "pseudo.hybrid_uspp" not in codes(with_params(_si_nc(lib), "system", input_dft="pbe0"))
    assert "pseudo.hybrid_uspp" not in codes(base)  # PAW without a hybrid is fine


def test_cutoff_ecutfock_unsupported(base, lib) -> None:
    nc = with_params(_si_nc(lib), "system", input_dft="pbe0", ecutfock=60.0)
    assert "cutoff.ecutfock_unsupported" in codes(nc)  # default SCF computes stress
    no_stress = with_params(nc, "control", tstress=False)
    assert "cutoff.ecutfock_unsupported" not in codes(no_stress)
    vc = with_params(no_stress, "control", calculation="vc-relax")
    assert "cutoff.ecutfock_unsupported" in codes(vc)
    paw = with_params(base, "system", input_dft="pbe0", ecutfock=60.0)
    assert "cutoff.ecutfock_unsupported" in codes(with_params(paw, "control", tstress=False))


def test_hybrid_parent_table() -> None:
    from pwgui.core.qe.pw_rules import hybrid_parent, is_hybrid

    assert hybrid_parent("PBE0") == "PBE"
    assert hybrid_parent(" hse ") == "PBE"
    assert hybrid_parent("PBESOL-AH") == "PBEsol"
    assert hybrid_parent("bhandhlyp") == "BLYP"
    assert hybrid_parent("scan0") == "SCAN"
    assert hybrid_parent("pbe") is None
    assert is_hybrid("b3lyp")
    assert not is_hybrid("pbesol")


def test_pseudo_spinorbit_needs_full(base, lib) -> None:
    so = with_params(base, "system", lspinorb=True, noncolin=True)
    assert "pseudo.spinorbit_needs_full" in codes(so)
    fe = Structure.from_ase(bulk("Fe", "bcc", a=2.87))
    full = PwCalculation.default_scf(fe, {"Fe": lib.get("Fe.rel-pbe-spn-kjpaw_psl.1.0.0.UPF")})
    assert "pseudo.spinorbit_needs_full" not in codes(
        with_params(full, "system", lspinorb=True, noncolin=True)
    )


def test_pseudo_several_dirs(lib, tmp_path) -> None:
    calc = _nasi(lib, "Si.pbe-n-kjpaw_psl.1.0.0.UPF")
    moved = dict(calc.pseudos)
    moved["Na"] = dataclasses.replace(moved["Na"], path=tmp_path / moved["Na"].filename)
    split = dataclasses.replace(calc, pseudos=moved)
    assert "pseudo.several_dirs" in codes(split)
    assert "pseudo.several_dirs" not in codes(dataclasses.replace(split, pseudo_dir=tmp_path))
    assert "pseudo.several_dirs" not in codes(calc)


def test_pseudo_cutoff_unknown(lib) -> None:
    oncv = _nasi(lib, "Si_ONCV_PBE-1.2.upf")
    paw = _nasi(lib, "Si.pbe-n-kjpaw_psl.1.0.0.UPF")
    issues = [i for i in oncv.validate() if i.code == "pseudo.cutoff_unknown"]
    assert [i.where for i in issues] == ["kind:Si"]
    assert issues[0].level == "warning"
    assert "pseudo.cutoff_unknown" not in codes(paw)


def _structure(positions, cell=(10, 10, 10), pbc=True, symbols="Si2") -> Structure:
    return Structure.from_ase(Atoms(symbols, positions=positions, cell=cell, pbc=pbc))


def test_geometry_overlap_and_close_contact(base) -> None:
    overlap = dataclasses.replace(base, structure=_structure([[0, 0, 0], [0.3, 0, 0]]))
    close = dataclasses.replace(base, structure=_structure([[0, 0, 0], [1.2, 0, 0]]))
    bonded = dataclasses.replace(base, structure=_structure([[0, 0, 0], [2.35, 0, 0]]))
    assert "geometry.overlap" in codes(overlap)
    assert "geometry.close_contact" not in codes(overlap)  # one issue per pair
    assert codes(close) >= {"geometry.close_contact"}
    assert "geometry.overlap" not in codes(close)
    assert not codes(bonded) & {"geometry.overlap", "geometry.close_contact"}
    (issue,) = [i for i in overlap.validate() if i.code == "geometry.overlap"]
    assert issue.where == "site:0"


def test_geometry_uses_minimum_image(base) -> None:
    # 0.2 Å apart across the periodic boundary, 9.8 Å apart in Cartesian coordinates
    wrapped = dataclasses.replace(base, structure=_structure([[0.1, 0, 0], [9.9, 0, 0]]))
    assert "geometry.overlap" in codes(wrapped)
    molecule = dataclasses.replace(
        base, structure=_structure([[0.1, 0, 0], [9.9, 0, 0]], pbc=False)
    )
    assert "geometry.overlap" not in codes(molecule)


def test_geometry_self_image(base) -> None:
    tiny = dataclasses.replace(
        base, structure=_structure([[0, 0, 0]], cell=(0.4, 5, 5), symbols="Si")
    )
    assert "geometry.overlap" in codes(tiny)


def test_magnetism_kind_moments_differ(base) -> None:
    atoms = bulk("Si", "diamond", a=5.431)
    atoms.set_initial_magnetic_moments([1.0, -1.0])
    s = Structure.from_ase(atoms)
    same_kind = dataclasses.replace(base, structure=s)
    calc = with_params(same_kind, "system", nspin=2)
    assert "magnetism.kind_moments_differ" in codes(calc)
    split = dataclasses.replace(
        calc,
        structure=s.with_kinds_from_magmoms(),
        pseudos={"Si1": base.pseudos["Si"], "Si2": base.pseudos["Si"]},
        per_kind={"starting_magnetization": {"Si1": 0.25, "Si2": -0.25}},
    )
    assert "magnetism.kind_moments_differ" not in codes(split)
    assert not has_errors(split.validate())


def test_kpoints_nonperiodic(base) -> None:
    slab = base.structure.replace(op="slab", pbc=np.array([True, True, False]))
    bad = dataclasses.replace(base, structure=slab, kpoints=KMesh((4, 4, 4)))
    good = dataclasses.replace(base, structure=slab, kpoints=KMesh((4, 4, 1)))
    assert "kpoints.nonperiodic" in codes(bad)
    assert "kpoints.nonperiodic" not in codes(good)


@pytest.mark.parametrize("occupations", ["tetrahedra", "tetrahedra_opt", "tetrahedra_lin"])
def test_tetrahedra_need_a_mesh(base, occupations) -> None:
    """pw.x: 'tetrahedra need automatic k-point grid' (setup.f90)."""
    tetra = with_params(without(base, "system", "smearing"), "system", occupations=occupations)
    tetra = dataclasses.replace(tetra, kpoints=KMesh((4, 4, 4)))
    assert "kpoints.tetrahedra_mesh" not in codes(tetra)
    path = KList(np.array([[0.0, 0, 0], [0.5, 0, 0.5]]), np.array([10, 1]), path=True)
    for kpoints in (path, KGamma()):
        assert "kpoints.tetrahedra_mesh" in codes(dataclasses.replace(tetra, kpoints=kpoints))
    smearing = dataclasses.replace(base, kpoints=path)
    assert "kpoints.tetrahedra_mesh" not in codes(smearing)


def test_levels(base) -> None:
    calc = with_params(with_params(base, "system", nat=3), "system", nspin=2)
    levels = {i.code: i.level for i in calc.validate()}
    assert levels["schema.managed"] == "error"
    assert levels["magnetism.no_starting_moment"] == "warning"


def test_magnetism_suggest_spin(lib) -> None:
    """Fe without moments and without spin: a note suggesting a spin-polarized run."""
    no_moments = bulk("Fe", "bcc", a=2.87)
    no_moments.set_initial_magnetic_moments([0.0])  # ASE's bulk Fe comes with 2.3 μB
    fe = Structure.from_ase(no_moments)
    plain = PwCalculation.default_scf(fe, {"Fe": lib.get("Fe.pbe-spn-rrkjus_psl.1.0.0.UPF")})
    found = {i.code: i for i in plain.validate()}
    assert found["magnetism.suggest_spin"].level == "info"
    assert "Fe" in found["magnetism.suggest_spin"].message
    spin = with_params(plain, "system", nspin=2)
    assert "magnetism.suggest_spin" not in codes(spin)  # spin already on (other rules apply)
    atoms = bulk("Fe", "bcc", a=2.87)
    atoms.set_initial_magnetic_moments([2.0])
    moments = PwCalculation.default_scf(
        Structure.from_ase(atoms), {"Fe": lib.get("Fe.pbe-spn-rrkjus_psl.1.0.0.UPF")}
    )
    assert "magnetism.suggest_spin" not in codes(moments)


def test_choose_prefers_nc_for_hybrids(lib) -> None:
    assert lib.choose("Si").pseudo_type == "PAW"
    assert lib.choose("Si", prefer_nc=True).filename == "Si_ONCV_PBE-1.2.upf"
    assert lib.choose("Fe", prefer_nc=True).pseudo_type == "US"  # no NC file: falls back


def test_relax_all_fixed(base) -> None:
    s = base.structure
    frozen = s.with_fixed(np.ones((s.nat, 3), bool))
    one_free = s.with_fixed([[True] * 3, [True, True, False]])
    for calculation in ("relax", "md"):
        calc = with_params(base, "control", calculation=calculation)
        assert "relax.all_fixed" in codes(dataclasses.replace(calc, structure=frozen))
        assert "relax.all_fixed" not in codes(dataclasses.replace(calc, structure=one_free))
    for calculation in ("scf", "vc-relax"):  # nothing to move, or the cell still moves
        calc = with_params(base, "control", calculation=calculation)
        assert "relax.all_fixed" not in codes(dataclasses.replace(calc, structure=frozen))


def _many_si(n: int) -> Structure:
    """n Si atoms along a line, 3 Å apart."""
    return Structure.from_ase(Atoms(f"Si{n}", positions=[(3.0 * i, 0, 0) for i in range(n)],
                                    cell=(3.0 * n, 10, 10), pbc=True))  # fmt: skip


def _labelled(base, s: Structure) -> PwCalculation:
    si = base.pseudos["Si"]
    return dataclasses.replace(base, structure=s, pseudos={k: si for k in s.species})


def test_kind_too_many(base) -> None:
    eleven = _many_si(11)
    labels = [f"Si{i}" for i in range(1, 10)] + ["Sia", "Sib"]
    assert "kind.too_many" in codes(_labelled(base, eleven.with_kinds(labels)))
    assert "kind.too_many" not in codes(_labelled(base, eleven.with_kinds([*labels[:10], "Si1"])))


def test_kind_label_overflow(base) -> None:
    s = _many_si(10)
    calc = with_params(_labelled(base, s.with_magmoms([0.5 * i for i in range(10)])), "system",
                       nspin=2)  # fmt: skip
    found = codes(calc)
    assert "kind.label_overflow" in found
    assert "magnetism.kind_moments_differ" not in found  # splitting cannot help here
    nine = with_params(_labelled(base, s.with_magmoms([0.5 * (i % 9) for i in range(10)])),
                       "system", nspin=2)  # fmt: skip
    found = codes(nine)
    assert "kind.label_overflow" not in found
    assert "magnetism.kind_moments_differ" in found
