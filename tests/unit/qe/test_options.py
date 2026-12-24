# SPDX-License-Identifier: GPL-3.0-or-later
"""CalcOptions → build_pw: defaults, units, precision levels, goldens per calculation type."""

import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from ase.io import read

from pwgui.core.qe.kpoints import KGamma, KList, KMesh
from pwgui.core.qe.options import (
    DEFAULT_DEGAUSS_EV,
    PRECISION_LEVELS,
    CalcOptions,
    MdOptions,
    OptionsError,
    PostOptions,
    RelaxOptions,
    ScfOptions,
    bands_with_empty,
    build_bands,
    build_nscf,
    build_pw,
    format_temperatures,
    irreducible_kpoints,
    occupied_bands,
    options_from,
    parse_temperatures,
    prefer_norm_conserving,
    pseudo_functional,
    spacing_for_mesh,
    suggest_resources,
)
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.run.export import export_deck, load_deck
from pwgui.core.structure.model import Structure
from pwgui.units import RY_BOHR_TO_EV_ANG

GOLDEN = Path(__file__).parents[2] / "data" / "golden"
PSEUDO_DIR = Path("pseudo")
PAW = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
NC = "Si_ONCV_PBE-1.2.upf"


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([Path(__file__).parents[2] / "data" / "pseudos"])
    library.refresh()
    return library


def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


def si_displaced() -> Structure:
    atoms = bulk("Si", "diamond", a=5.431)
    atoms.positions[1] += [0.05, 0.0, -0.03]
    return Structure.from_ase(atoms, label="Si displaced")


def build(lib, options: CalcOptions, structure=None, pseudo=PAW) -> PwCalculation:
    calc = build_pw(structure or si(), {"Si": lib.get(pseudo)}, options)
    return dataclasses.replace(calc, pseudo_dir=PSEUDO_DIR)


def cases(lib) -> dict[str, PwCalculation]:
    return {
        "si-relax": build(lib, CalcOptions(calculation="relax", title="Si relax"), si_displaced()),
        "si-vcrelax": build(
            lib,
            CalcOptions(
                calculation="vc-relax",
                precision="high",
                relax=RelaxOptions(press_gpa=1.0, cell="ibrav", max_steps=100),
            ),
        ),
        "si-md": build(
            lib,
            CalcOptions(
                calculation="md",
                precision="low",
                md=MdOptions(dt_fs=2.0, steps=20, thermostat="svr", temperature_k=500.0),
            ),
        ),
        "si-insulator": build(
            lib,
            CalcOptions(occupations="fixed", scf=ScfOptions(mixing_beta=0.3, max_steps=200)),
        ),
        "si-pbe0-nc": build(lib, CalcOptions(functional="pbe0"), pseudo=NC),
    }


#: deliberate: Low precision scales cutoffs below the suggestion; the ONCV file has none
EXPECTED_ISSUES = {
    "si-md": {"cutoff.below_suggestion"},
    "si-pbe0-nc": {"pseudo.hybrid_on_parent", "pseudo.cutoff_unknown"},
}


@pytest.mark.parametrize("name", ["si-relax", "si-vcrelax", "si-md", "si-insulator", "si-pbe0-nc"])
def test_golden(lib, name) -> None:
    calc = cases(lib)[name]
    text = calc.to_text()
    path = GOLDEN / f"{name}.pw.in"
    if os.environ.get("PWGUI_UPDATE_GOLDEN"):
        path.write_text(text)
    assert text == path.read_text(), f"{name}: regenerate with PWGUI_UPDATE_GOLDEN=1 and review"
    assert {i.code for i in calc.validate()} == EXPECTED_ISSUES.get(name, set())


@pytest.mark.parametrize("name", ["si-relax", "si-vcrelax", "si-md"])
def test_golden_reads_back_with_ase(lib, tmp_path, name) -> None:
    calc = cases(lib)[name]
    path = tmp_path / "pw.in"
    path.write_text(calc.to_text())
    atoms = read(path, format="espresso-in")
    assert np.allclose(atoms.positions, calc.structure.positions, atol=1e-8)


def test_default_scf_is_build_pw_default(lib) -> None:
    s = si()
    p = {"Si": lib.get(PAW)}
    assert PwCalculation.default_scf(s, p).to_text() == build_pw(s, p).to_text()
    assert build_pw(s, p, CalcOptions()).to_text() == build_pw(s, p).to_text()


def test_unit_conversions(lib) -> None:
    relax = build(lib, CalcOptions(calculation="relax", relax=RelaxOptions(fmax_ev_ang=0.026)))
    assert relax.get("control", "forc_conv_thr") == pytest.approx(1e-3, rel=0.02)
    normal = build(lib, CalcOptions(calculation="relax"))
    assert normal.get("control", "forc_conv_thr") == pytest.approx(
        0.02 / RY_BOHR_TO_EV_ANG, rel=2e-3
    )
    assert normal.get("system", "degauss") == 0.01  # 0.136 eV, written exactly
    assert build(lib, CalcOptions(degauss_ev=0.136)).get("system", "degauss") == 0.01
    vc = build(lib, CalcOptions(calculation="vc-relax", relax=RelaxOptions(press_gpa=1.0)))
    assert vc.params()["cell"]["press"] == 10.0  # kbar
    md = build(lib, CalcOptions(calculation="md", md=MdOptions(dt_fs=1.0)))
    assert md.get("control", "dt") == 20.7  # Ry atomic time units
    scf = build(lib, CalcOptions(scf=ScfOptions(conv_thr_ev=1.36e-8)))
    assert scf.get("electrons", "conv_thr") == 1e-9


def test_precision_levels_are_monotone(lib) -> None:
    order = ["low", "normal", "high", "accurate"]
    calcs = [build(lib, CalcOptions(precision=name)) for name in order]  # type: ignore[arg-type]
    wfc = [c.get("system", "ecutwfc") for c in calcs]
    meshes = [np.prod(c.kpoints.mesh) for c in calcs]
    conv = [c.get("electrons", "conv_thr") for c in calcs]
    assert wfc == sorted(wfc)
    assert len(set(wfc)) == 4
    assert meshes == sorted(meshes)
    assert conv == sorted(conv, reverse=True)
    for level in PRECISION_LEVELS.values():
        assert level.kspacing > 0
        assert level.fmax_ev_ang > 0
    with pytest.raises(OptionsError, match="Unknown precision"):
        build(lib, CalcOptions(precision="extreme"))  # type: ignore[arg-type]


def test_explicit_cutoffs(lib) -> None:
    default = build(lib, CalcOptions())
    dual = default.get("system", "ecutrho") / default.get("system", "ecutwfc")
    only_wfc = build(lib, CalcOptions(ecutwfc_ry=60))
    assert only_wfc.get("system", "ecutwfc") == 60.0
    assert only_wfc.get("system", "ecutrho") == pytest.approx(60 * dual)
    both = build(lib, CalcOptions(ecutwfc_ry=60, ecutrho_ry=200))
    assert both.get("system", "ecutrho") == 200.0  # kept as given, and reported:
    assert "cutoff.ecutrho_too_small" in {i.code for i in both.validate()}
    assert build(lib, CalcOptions(ecutrho_ry=500)).get("system", "ecutrho") == 500.0


def test_only_non_default_values_are_written(lib) -> None:
    text = build(lib, CalcOptions()).to_text()
    for name in ("mixing_beta", "mixing_mode", "electron_maxstep", "diagonalization", "title"):
        assert name not in text
    changed = build(lib, CalcOptions(scf=ScfOptions(mixing_beta=0.3, diagonalization="cg")))
    assert changed.get("electrons", "mixing_beta") == 0.3
    assert changed.get("electrons", "diagonalization") == "cg"
    relax = build(lib, CalcOptions(calculation="relax"))
    assert relax.get("control", "nstep") is None  # 50 is pw.x's default


def test_overrides_win_case_insensitively(lib) -> None:
    calc = build(
        lib,
        CalcOptions(
            calculation="relax",
            overrides={"control": {"FORC_CONV_THR": 1e-4}, "system": {"nbnd": 12}},
        ),
    )
    control = calc.params()["control"]
    assert [k for k in control if k.lower() == "forc_conv_thr"] == ["forc_conv_thr"]  # one
    assert calc.get("control", "forc_conv_thr") == 1e-4
    assert calc.get("system", "nbnd") == 12


def test_spin_modes(lib) -> None:
    fe = bulk("Fe", "bcc", a=2.87)
    fe.set_initial_magnetic_moments([2.0])
    s = Structure.from_ase(fe)
    p = {"Fe": lib.get("Fe.pbe-spn-rrkjus_psl.1.0.0.UPF")}
    auto = build_pw(s, p, CalcOptions())
    assert auto.get("system", "nspin") == 2
    assert auto.per_kind["starting_magnetization"]
    none = build_pw(s, p, CalcOptions(spin="none"))
    assert none.get("system", "nspin") is None
    assert not none.per_kind
    soc = build_pw(s, p, CalcOptions(spin="soc"))
    assert soc.get("system", "noncolin") is True
    assert soc.get("system", "lspinorb") is True
    plain = build_pw(si(), {"Si": lib.get(PAW)}, CalcOptions(spin="auto"))
    assert plain.get("system", "nspin") is None


def test_gamma_for_molecules(lib) -> None:
    from ase import Atoms

    mol = Atoms("Si2", positions=[[0, 0, 0], [2.3, 0, 0]], cell=[10, 10, 10], pbc=False)
    calc = build_pw(Structure.from_ase(mol), {"Si": lib.get(PAW)})
    assert isinstance(calc.kpoints, KGamma)


def test_pseudo_choice_for_functional() -> None:
    assert pseudo_functional(CalcOptions()) == "PBE"
    assert pseudo_functional(CalcOptions(functional="pbe0")) == "PBE"
    assert pseudo_functional(CalcOptions(functional="hse")) == "PBE"
    assert pseudo_functional(CalcOptions(functional="pbesol")) == "PBEsol"
    assert prefer_norm_conserving(CalcOptions(functional="pbe0"))
    assert not prefer_norm_conserving(CalcOptions(functional="pbesol"))
    assert not prefer_norm_conserving(CalcOptions())


def test_suggest_resources(lib) -> None:
    calc = build(lib, CalcOptions())
    nks = irreducible_kpoints(calc)
    assert isinstance(calc.kpoints, KMesh)
    assert 1 < nks < np.prod(calc.kpoints.mesh)  # symmetry reduces the mesh
    spec = suggest_resources(calc, 14)
    assert spec.nprocs == 14
    assert spec.npool is not None
    assert 14 % spec.npool == 0
    assert spec.npool <= nks
    assert suggest_resources(calc, 1).npool is None
    gamma = dataclasses.replace(calc, kpoints=KGamma())
    assert suggest_resources(gamma, 8).npool is None
    spin = build(lib, dataclasses.replace(CalcOptions(), spin="collinear"))
    assert irreducible_kpoints(spin) == 2 * nks


def test_default_degauss_is_one_hundredth_rydberg() -> None:
    assert pytest.approx(0.136057, rel=1e-5) == DEFAULT_DEGAUSS_EV


def test_md_turns_symmetry_off(lib) -> None:
    """pw.x aborts in checkallsym once thermostat velocities break the symmetry; symmetrized
    forces would also keep an MD trajectory artificially symmetric."""
    for calc in ("md", "vc-md"):
        assert build(lib, CalcOptions(calculation=calc)).get("system", "nosym") is True
    for calc in ("scf", "relax", "vc-relax"):
        assert build(lib, CalcOptions(calculation=calc)).get("system", "nosym") is None


def md_codes(calc) -> set[str]:
    return {i.code for i in calc.validate() if i.code.startswith("md.")}


def test_md_thermostats(lib) -> None:
    """pw.x's nraise is 1 by default: the thermostat would act at every step."""
    svr = build(lib, CalcOptions(calculation="md", md=MdOptions(dt_fs=2.0, thermostat="svr")))
    assert svr.get("ions", "nraise") == 50  # 100 fs
    assert md_codes(svr) == set()
    fast = MdOptions(thermostat="svr", coupling_fs=2.0)
    assert md_codes(build(lib, CalcOptions(calculation="md", md=fast))) == {"md.thermostat_strong"}
    start = build(lib, CalcOptions(calculation="md"))  # the temperature shown is used
    assert start.get("ions", "ion_temperature") == "initial"
    assert start.get("ions", "tempw") == 300.0
    assert start.get("ions", "nraise") is None
    assert md_codes(start) == set()
    rest = build(lib, CalcOptions(calculation="md", md=MdOptions(thermostat="not_controlled")))
    assert md_codes(rest) == {"md.from_rest"}


def test_variable_cell_md_moves_the_cell(lib) -> None:
    """pw.x's cell_dynamics is 'none' by default, and vc-md ignores most thermostats."""
    options = CalcOptions(calculation="vc-md", relax=RelaxOptions(press_gpa=2.0))
    vc = build(lib, options)
    assert vc.get("cell", "cell_dynamics") == "w"
    assert vc.get("cell", "press") == 20.0
    assert md_codes(vc) == set()
    back, _ = options_from(vc)
    assert back.relax.press_gpa == 2.0
    assert back.overrides == {}
    fixed = dataclasses.replace(options, overrides={"cell": {"cell_dynamics": None}})
    assert md_codes(build(lib, fixed)) == {"md.cell_fixed"}
    for name in ("svr", "berendsen", "andersen"):
        ignored = dataclasses.replace(options, md=MdOptions(thermostat=name))
        assert "md.thermostat_ignored" in md_codes(build(lib, ignored))
    rescaled = dataclasses.replace(options, md=MdOptions(thermostat="rescaling", coupling_fs=20))
    assert md_codes(build(lib, rescaled)) == set()
    assert options_from(build(lib, rescaled))[0].md.coupling_fs == 20


# ---------------------------------------------------------------- options_from (M1 WP6)
def rebuild(calc: PwCalculation, options: CalcOptions) -> PwCalculation:
    rebuilt = build_pw(calc.structure, calc.pseudos, options, qe_version=calc.qe_version)
    return dataclasses.replace(rebuilt, pseudo_dir=calc.pseudo_dir)


@pytest.mark.parametrize("name", ["si-relax", "si-vcrelax", "si-md", "si-insulator", "si-pbe0-nc"])
def test_options_from_rebuilds_golden(lib, name) -> None:
    calc = cases(lib)[name]
    options, notes = options_from(calc)
    assert notes == []
    assert rebuild(calc, options).to_text() == calc.to_text()
    assert options.overrides == {}  # all structured fields
    assert options.per_kind == {}
    assert options.calculation == calc.get("control", "calculation")


def test_options_from_finds_the_level_and_fields(lib) -> None:
    calcs = cases(lib)
    vc, _ = options_from(calcs["si-vcrelax"])
    assert vc.precision == "high"
    assert (vc.relax.press_gpa, vc.relax.cell, vc.relax.max_steps) == (1.0, "ibrav", 100)
    assert vc.relax.fmax_ev_ang is None  # the level's: it follows a level change
    md, _ = options_from(calcs["si-md"])
    assert (md.precision, md.md.thermostat, md.md.steps) == ("low", "svr", 20)
    assert md.md.dt_fs == 2.0  # the roundest value that writes the same dt
    insulator, _ = options_from(calcs["si-insulator"])
    assert insulator.occupations == "fixed"
    assert (insulator.scf.mixing_beta, insulator.scf.max_steps) == (0.3, 200)
    assert options_from(calcs["si-pbe0-nc"])[0].functional == "pbe0"


def test_options_from_keeps_what_it_cannot_express(lib) -> None:
    calc = build(lib, CalcOptions(ecutwfc_ry=33.0))
    params = calc.params()
    params["system"]["nbnd"] = 12  # no field: an override
    del params["control"]["tstress"]  # build_pw always writes it: removed by a None override
    params["electrons"]["conv_thr"] = 1.234e-9  # 4 digits: not a 3-digit eV value
    calc = dataclasses.replace(
        calc,
        parameters=params,
        kpoints=KMesh((3, 5, 7), (1, 1, 1)),
        per_kind={"starting_charge": {"Si": 0.5}},
    )
    options, notes = options_from(calc)
    assert notes == []
    assert options.ecutwfc_ry == 33.0
    assert options.kpoints == KMesh((3, 5, 7), (1, 1, 1))
    assert options.overrides == {
        "control": {"tstress": None},
        "electrons": {"conv_thr": 1.234e-9},
        "system": {"nbnd": 12},
    }
    assert options.per_kind == {"starting_charge": {"Si": 0.5}}
    assert rebuild(calc, options).to_text() == calc.to_text()


def test_options_from_uses_a_spacing_when_one_gives_the_mesh(lib) -> None:
    calc = build(lib, CalcOptions(kspacing=0.3))
    options, _ = options_from(calc)
    assert (options.kspacing, options.kpoints) == (0.3, None)
    assert spacing_for_mesh(si(), (5, 5, 5)) is not None
    assert spacing_for_mesh(si(), (2, 5, 9)) is None  # anisotropic by hand


def test_options_from_deck_round_trip(lib, tmp_path) -> None:
    for name, calc in cases(lib).items():
        export_deck(calc, tmp_path / name, scripts=())
        loaded, _ = load_deck(tmp_path / name)
        options, notes = options_from(loaded)
        assert notes == [], name
        assert rebuild(loaded, options).to_text() == loaded.to_text(), name


def test_none_override_and_per_kind_in_build_pw(lib) -> None:
    calc = build(
        lib,
        CalcOptions(
            overrides={"control": {"tprnfor": None}},
            per_kind={"starting_magnetization": {"Si": 0.2}},
        ),
    )
    assert calc.get("control", "tprnfor") is None
    assert "starting_magnetization(1) = 0.2" in calc.to_text()


def test_none_overrides_leave_no_empty_namelist(lib) -> None:
    calc = build(lib, CalcOptions(calculation="relax", overrides={"ions": {"ion_dynamics": None}}))
    assert "ions" not in calc.params()
    assert "&IONS\n/" in calc.to_text()  # pw.x still reads the namelist for a relaxation


# ---------------------------------------------------------------------- bands and nscf steps
#: Γ–X–W of the FCC primitive cell (crystal coordinates), 20 and 10 points per segment
SI_PATH = KList(
    np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.5], [0.5, 0.25, 0.75]]),
    np.array([20, 10, 1]),
    path=True,
)


def step_cases(lib) -> dict[str, PwCalculation]:
    scf = build(lib, CalcOptions())
    return {"si-bands": build_bands(scf, SI_PATH), "si-nscf": build_nscf(scf)}


@pytest.mark.parametrize("name", ["si-bands", "si-nscf"])
def test_golden_steps(lib, name) -> None:
    calc = step_cases(lib)[name]
    text = calc.to_text()
    path = GOLDEN / f"{name}.pw.in"
    if os.environ.get("PWGUI_UPDATE_GOLDEN"):
        path.write_text(text)
    assert text == path.read_text(), f"{name}: regenerate with PWGUI_UPDATE_GOLDEN=1 and review"
    assert calc.validate() == []


def test_band_counts(lib) -> None:
    si_calc = build(lib, CalcOptions())
    assert occupied_bands(si_calc) == 4  # 2 atoms × 4 valence electrons, 2 per band
    assert bands_with_empty(si_calc) == 12  # 4 + 8 beats ⌈1.2·4⌉
    charged = build(lib, CalcOptions(charge=1.0))
    assert occupied_bands(charged) == 4  # 7 electrons: the last band is half full
    noncollinear = build(lib, CalcOptions(spin="noncollinear"))
    assert occupied_bands(noncollinear) == 8
    big = build(
        lib,
        CalcOptions(),
        structure=Structure.from_ase(bulk("Si", "diamond", a=5.431, cubic=True) * (3, 3, 3)),
    )
    assert occupied_bands(big) == 432
    assert bands_with_empty(big) == 519  # ⌈1.2·432⌉ beats 432 + 8


def test_bands_step(lib) -> None:
    relax = build(lib, CalcOptions(calculation="relax"))
    bands = build_bands(relax, SI_PATH)
    params = bands.params()
    assert params["control"]["calculation"] == "bands"
    assert not {"tprnfor", "tstress", "forc_conv_thr", "etot_conv_thr"} & set(params["control"])
    assert "ions" not in params
    assert params["system"]["nbnd"] == 12
    assert params["electrons"]["diago_full_acc"] is True
    assert params["system"]["ecutwfc"] == relax.params()["system"]["ecutwfc"]
    assert bands.kpoints is SI_PATH
    assert bands.structure is relax.structure
    assert bands.pseudos == relax.pseudos
    assert "K_POINTS crystal_b" in bands.to_text()
    with pytest.raises(OptionsError, match="k-path"):
        build_bands(relax, KList(np.eye(3), np.ones(3)))


def test_bands_step_keeps_more_bands_and_leaves_tetrahedra(lib) -> None:
    scf = build(lib, CalcOptions(occupations="tetrahedra_opt", overrides={"system": {"nbnd": 20}}))
    bands = build_bands(scf, SI_PATH)
    assert bands.params()["system"]["nbnd"] == 20
    assert bands.params()["system"]["occupations"] == "smearing"  # tetrahedra need a mesh
    assert not [i for i in bands.validate() if i.level == "error"]
    assert build_bands(scf, SI_PATH, PostOptions(nbnd=30)).params()["system"]["nbnd"] == 30


def test_nscf_step(lib) -> None:
    scf = build(lib, CalcOptions())
    nscf = build_nscf(scf)
    assert isinstance(scf.kpoints, KMesh)
    assert isinstance(nscf.kpoints, KMesh)
    assert nscf.kpoints.mesh == tuple(2 * n for n in scf.kpoints.mesh)
    system = nscf.params()["system"]
    assert system["occupations"] == "tetrahedra_opt"
    assert "smearing" not in system
    assert "degauss" not in system
    assert nscf.params()["control"]["calculation"] == "nscf"
    spaced = build_nscf(scf, PostOptions(nscf_kspacing=0.5))
    assert spaced.kpoints == KMesh((5, 5, 5))
    smeared = build_nscf(
        build(lib, CalcOptions(occupations="fixed")), PostOptions(nscf_occupations="smearing")
    )
    assert smeared.params()["system"]["occupations"] == "smearing"
    assert smeared.params()["system"]["degauss"] == pytest.approx(0.01)


def test_nscf_mesh_stays_one_along_vacuum(lib) -> None:
    slab = si().replace(op="slab", pbc=np.array([True, True, False]))
    scf = build(lib, CalcOptions(), structure=slab)
    assert isinstance(scf.kpoints, KMesh)
    nscf = build_nscf(scf)
    assert nscf.kpoints.mesh[2] == 1
    assert nscf.kpoints.mesh[:2] == tuple(2 * n for n in scf.kpoints.mesh[:2])


def test_bands_step_from_the_options_path(lib) -> None:
    from pwgui.core.qe.kpath import kpath

    scf = build(lib, CalcOptions())
    post = PostOptions(path_density=10.0, path="GXL")
    path = kpath(scf.structure, post.path_density, post.path)
    bands = build_bands(scf, path.to_klist(), post)
    assert isinstance(bands.kpoints, KList)
    assert len(bands.kpoints.kpts) == 3
    assert bands.validate() == []


def test_temperatures() -> None:
    assert parse_temperatures("300, 100;50.5,") == (300.0, 100.0, 50.5)
    assert parse_temperatures("100:500:100") == (100.0, 200.0, 300.0, 400.0, 500.0)
    assert parse_temperatures("50, 100:290:100, 200") == (50.0, 100.0, 200.0)  # up to 290, once
    assert parse_temperatures("") == ()
    for bad in ("warm", "300, warm", "100:500", "500:100:50", "100:500:0", "1:2:3:4", "nan"):
        with pytest.raises(ValueError, match="100:500:50"):
            parse_temperatures(bad)
    for values in ((300.0,), (100.0, 200.0, 300.0), (100.0, 150.0, 200.0, 250.0), (1.0, 2, 4, 5)):
        assert parse_temperatures(format_temperatures(values)) == values
    assert format_temperatures((100.0, 150.0, 200.0, 250.0)) == "100:250:50"
