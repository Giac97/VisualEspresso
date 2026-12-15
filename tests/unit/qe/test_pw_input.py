# SPDX-License-Identifier: GPL-3.0-or-later
"""pw.x writer: golden inputs, determinism, round trip through ASE, per-kind mapping."""

import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import read

from pwgui.core.qe.kpoints import KGamma, KList, KMesh
from pwgui.core.qe.pseudos import PseudoInfo, PseudoLibrary
from pwgui.core.qe.pw_input import HubbardSpec, PwCalculation, starting_magnetization
from pwgui.core.structure.model import Structure
from pwgui.errors import ValidationError

GOLDEN = Path(__file__).parents[2] / "data" / "golden"
PSEUDO_DIR = Path("pseudo")  # explicit, so golden files don't depend on the checkout path


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([Path(__file__).parents[2] / "data" / "pseudos"])
    library.refresh()
    return library


def _pseudo(lib: PseudoLibrary, name: str) -> PseudoInfo:
    return lib.get(name)


def o_paw(lib: PseudoLibrary) -> PseudoInfo:
    """A PBE PAW oxygen built in memory (the fixtures' only O file is LDA)."""
    si = _pseudo(lib, "Si.pbe-n-kjpaw_psl.1.0.0.UPF")
    return dataclasses.replace(
        si,
        path=si.path.with_name("O.pbe-n-kjpaw_psl.1.0.0.UPF"),
        element="O",
        z_valence=6.0,
        wfc_cutoff_ry=47.0,
        rho_cutoff_ry=323.0,
    )


def si_structure() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


def fe_bcc() -> Structure:
    atoms = bulk("Fe", "bcc", a=2.87)
    atoms.set_initial_magnetic_moments([2.5])
    return Structure.from_ase(atoms, label="Fe")


def feo_afm() -> Structure:
    atoms = bulk("FeO", "rocksalt", a=4.33, cubic=True)
    moments = [4.0 if s == "Fe" else 0.0 for s in atoms.get_chemical_symbols()]
    # AFM along [001] layers: Fe at z = 0 up, z = 1/2 down
    for i, (s, p) in enumerate(
        zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions(), strict=True)
    ):
        if s == "Fe" and p[2] > 0.25:
            moments[i] = -4.0
    atoms.set_initial_magnetic_moments(moments)
    return Structure.from_ase(atoms, label="FeO").with_kinds_from_magmoms()


def cases(lib: PseudoLibrary) -> dict[str, PwCalculation]:
    si_nc = PwCalculation.default_scf(si_structure(), {"Si": _pseudo(lib, "Si_ONCV_PBE-1.2.upf")})
    si_paw = PwCalculation.default_scf(
        si_structure(), {"Si": _pseudo(lib, "Si.pbe-n-kjpaw_psl.1.0.0.UPF")}
    )
    fe = PwCalculation.default_scf(
        fe_bcc(), {"Fe": _pseudo(lib, "Fe.pbe-spn-rrkjus_psl.1.0.0.UPF")}
    )
    feo = PwCalculation.default_scf(
        feo_afm(),
        {"Fe": _pseudo(lib, "Fe.pbe-spn-rrkjus_psl.1.0.0.UPF"), "O": o_paw(lib)},
        kspacing=0.3,
    )
    feo = dataclasses.replace(feo, hubbard=HubbardSpec(u={("Fe1", "3d"): 4.3, ("Fe2", "3d"): 4.3}))
    return {
        name: dataclasses.replace(calc, pseudo_dir=PSEUDO_DIR)
        for name, calc in {
            "si-nc": si_nc,
            "si-paw": si_paw,
            "fe-bcc-spin": fe,
            "feo-afm": feo,
        }.items()
    }


@pytest.mark.parametrize("name", ["si-nc", "si-paw", "fe-bcc-spin", "feo-afm"])
def test_golden(lib, name) -> None:
    calc = cases(lib)[name]
    text = calc.to_text()
    path = GOLDEN / f"{name}.pw.in"
    if os.environ.get("PWGUI_UPDATE_GOLDEN"):
        path.write_text(text)
    assert text == path.read_text(), f"{name}: regenerate with PWGUI_UPDATE_GOLDEN=1 and review"
    assert calc.to_text() == text  # deterministic


@pytest.mark.parametrize("name", ["si-nc", "si-paw", "fe-bcc-spin", "feo-afm"])
def test_round_trip_through_ase(lib, tmp_path, name) -> None:
    calc = cases(lib)[name]
    path = tmp_path / "pw.in"
    path.write_text(calc.to_text())
    atoms = read(path, format="espresso-in")
    s = calc.structure
    assert np.allclose(atoms.cell[:], s.cell, atol=1e-8)
    assert np.allclose(atoms.positions, s.positions, atol=1e-8)
    assert atoms.get_chemical_symbols() == s.symbols


def test_default_scf(lib) -> None:
    calc = cases(lib)
    paw = calc["si-paw"].params()
    assert paw["system"]["ecutwfc"] == 44.0
    assert paw["system"]["ecutrho"] == 176.0  # ≥ 4 × ecutwfc after rounding up
    assert paw["electrons"]["conv_thr"] == 2e-9
    assert isinstance(calc["si-paw"].kpoints, KMesh)
    nc = calc["si-nc"].params()["system"]
    assert (nc["ecutwfc"], nc["ecutrho"]) == (60.0, 240.0)  # NC fallback
    assert "nspin" not in paw["system"]
    fe = calc["fe-bcc-spin"]
    assert fe.get("system", "nspin") == 2
    assert fe.per_kind["starting_magnetization"] == {"Fe": 0.1562}  # 2.5 μB / 16 e⁻


def test_default_scf_molecule_uses_gamma(lib) -> None:
    atoms = Atoms("Si2", positions=[[0, 0, 0], [2.3, 0, 0]], cell=[10, 10, 10], pbc=False)
    calc = PwCalculation.default_scf(
        Structure.from_ase(atoms), {"Si": _pseudo(lib, "Si_ONCV_PBE-1.2.upf")}
    )
    assert isinstance(calc.kpoints, KGamma)
    assert "K_POINTS gamma\n" in calc.to_text()


def test_starting_magnetization_by_kind(lib) -> None:
    s = feo_afm()
    fe = _pseudo(lib, "Fe.pbe-spn-rrkjus_psl.1.0.0.UPF")
    assert s.species == ["Fe1", "O", "Fe2"] or s.species == ["Fe1", "Fe2", "O"]
    start = starting_magnetization(s, {"Fe1": fe, "Fe2": fe, "O": o_paw(lib)})
    assert start == {**{k: 0.0 for k in s.species}, "Fe1": 0.25, "Fe2": -0.25}
    text = cases(lib)["feo-afm"].to_text()
    index = {k: i + 1 for i, k in enumerate(s.species)}
    assert f"starting_magnetization({index['Fe1']}) = 0.25\n" in text
    assert f"starting_magnetization({index['Fe2']}) = -0.25\n" in text
    assert "HUBBARD {ortho-atomic}\n  U Fe1-3d 4.3\n  U Fe2-3d 4.3\n" in text


def test_starting_magnetization_none_without_moments() -> None:
    assert starting_magnetization(si_structure(), {}) == {}


def test_fixed_atoms_write_if_pos(lib) -> None:
    s = si_structure().replace(op="fix", fixed=[[True, True, True], [False, False, True]])
    calc = PwCalculation.default_scf(s, {"Si": _pseudo(lib, "Si_ONCV_PBE-1.2.upf")})
    lines = calc.to_text().splitlines()
    i = lines.index("ATOMIC_POSITIONS crystal")
    assert lines[i + 1].endswith("  0 0 0")
    assert lines[i + 2].endswith("  1 1 0")
    assert "  1 1 1" not in calc.to_text()
    with_fixed = calc.to_text()
    no_fixed = PwCalculation.default_scf(si_structure(), calc.pseudos).to_text()
    assert " 0 0 0\n" in with_fixed
    assert " 0 0 0\n" not in no_fixed.split("ATOMIC_POSITIONS")[1].split("K_POINTS")[0]


def test_namelists_by_calculation(lib) -> None:
    base = cases(lib)["si-paw"]
    params = base.params()
    scf = base.to_text()
    assert "&IONS" not in scf
    assert "&CELL" not in scf
    params["control"]["calculation"] = "vc-relax"
    params["ions"] = {"ion_dynamics": "bfgs"}
    params["cell"] = {"press_conv_thr": 0.1}
    text = dataclasses.replace(base, parameters=params).to_text()
    assert (
        text.index("&ELECTRONS")
        < text.index("&IONS")
        < text.index("&CELL")
        < text.index("ATOMIC_SPECIES")
    )
    assert "  press_conv_thr = 0.1\n" in text


def test_names_are_case_insensitive_and_written_lower_case(lib) -> None:
    base = cases(lib)["si-paw"]
    params = {"CONTROL": {"Calculation": "scf"}, "System": {"ECUTWFC": 44, "ecutrho": 176.0}}
    text = dataclasses.replace(base, parameters=params).to_text()
    assert "  ecutwfc = 44.0\n" in text  # INTEGER literal written as the schema's REAL
    assert "  calculation = 'scf'\n" in text


def test_kpoint_list(lib) -> None:
    kl = KList(np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]), np.array([1.0, 2.0]))
    calc = dataclasses.replace(cases(lib)["si-paw"], kpoints=kl)
    assert "K_POINTS crystal\n  2\n" in calc.to_text()


def test_kpoint_path(lib) -> None:
    """Band paths are written as ``crystal_b``: each weight is the number of points to the next
    vertex (an integer), and the path survives the JSON round trip."""
    path = KList(
        np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.5], [0.5, 0.25, 0.75]]),
        np.array([20, 7, 1]),
        path=True,
    )
    calc = dataclasses.replace(cases(lib)["si-paw"], kpoints=path)
    text = calc.to_text()
    assert "K_POINTS crystal_b\n  3\n" in text
    assert "      0.5000000000     0.0000000000     0.5000000000 7\n" in text
    again = PwCalculation.from_dict(calc.to_dict(), calc.structure, lib)
    assert isinstance(again.kpoints, KList)
    assert again.kpoints.path
    assert again.to_text() == text
    plain = KList(np.eye(3), np.ones(3))
    assert "path" not in dataclasses.replace(calc, kpoints=plain).to_dict()["kpoints"]


def test_refuses_to_write_with_errors(lib) -> None:
    calc = dataclasses.replace(cases(lib)["si-paw"], pseudos={})
    with pytest.raises(ValidationError, match="No pseudopotential for kind Si") as err:
        calc.to_text()
    assert any(i.code == "pseudo.missing" for i in err.value.issues)
    text = calc.to_text(force=True)
    assert "<no pseudopotential for Si>" in text


def test_pseudo_dir_defaults_to_common_directory(lib) -> None:
    calc = dataclasses.replace(cases(lib)["si-paw"], pseudo_dir=None)
    expected = str(_pseudo(lib, "Si.pbe-n-kjpaw_psl.1.0.0.UPF").path.parent)
    assert f"  pseudo_dir = '{expected}'\n" in calc.to_text()


def test_pseudos_by_element_expand_to_kinds(lib) -> None:
    calc = cases(lib)["feo-afm"]
    assert set(calc.pseudos) == {"Fe1", "Fe2", "O"}


# ------------------------------------------------------------------ JSON (WP8 decks, WP9 projects)
@pytest.mark.parametrize("name", ["si-nc", "si-paw", "fe-bcc-spin", "feo-afm"])
def test_json_round_trip_is_byte_identical(lib, name) -> None:
    import json

    calc = cases(lib)[name]
    if name == "feo-afm":  # its O pseudo is synthetic (in memory), give the library a real one
        calc = dataclasses.replace(
            calc, pseudos={**calc.pseudos, "O": _pseudo(lib, "O.pz-us-v1.UPF")}
        )
    data = json.loads(json.dumps(calc.to_dict(md5=lib.md5)))
    structure = Structure.from_dict(json.loads(json.dumps(calc.structure.to_dict())))
    again = PwCalculation.from_dict(data, structure, lib)
    assert again.to_text(force=True) == calc.to_text(force=True)
    assert again.to_dict(md5=lib.md5) == data


def test_json_kpoint_variants(lib) -> None:
    base = cases(lib)["si-paw"]
    for kpoints in (KGamma(), KMesh((2, 3, 4), (1, 0, 1)), KList(np.eye(3), np.ones(3), "tpiba")):
        calc = dataclasses.replace(base, kpoints=kpoints)
        again = PwCalculation.from_dict(calc.to_dict(), calc.structure, lib)
        assert again.to_text() == calc.to_text()


def test_json_with_resolved_pseudos(lib, tmp_path) -> None:
    """Pseudopotentials given by kind (a workflow's supervisor has no library): still checked
    by md5, and a kind without one is an error."""
    import shutil

    from pwgui.errors import PseudoError

    calc = cases(lib)["si-paw"]
    data = calc.to_dict()
    again = PwCalculation.from_dict(data, calc.structure, dict(calc.pseudos))
    assert again.to_text() == calc.to_text()
    edited = tmp_path / calc.pseudos["Si"].filename
    shutil.copy(calc.pseudos["Si"].path, edited)
    edited.write_text(edited.read_text() + "\n<!-- edited -->\n")
    moved = {"Si": dataclasses.replace(calc.pseudos["Si"], path=edited, md5=None)}
    with pytest.raises(PseudoError, match="differs from the file this calculation used"):
        PwCalculation.from_dict(data, calc.structure, moved)
    with pytest.raises(PseudoError, match="kind Si"):
        PwCalculation.from_dict(data, calc.structure, {})


def test_json_detects_changed_pseudo_and_structure(lib, tmp_path) -> None:
    import shutil

    from pwgui.errors import PseudoError, StructureError

    calc = cases(lib)["si-paw"]
    data = calc.to_dict()
    copy = tmp_path / "pseudos"
    shutil.copytree(Path(__file__).parents[2] / "data" / "pseudos", copy)
    target = copy / "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
    target.write_text(target.read_text() + "\n<!-- edited -->\n")
    edited = PseudoLibrary([copy])
    edited.refresh()
    with pytest.raises(PseudoError, match="differs from the file this calculation used"):
        PwCalculation.from_dict(data, calc.structure, edited)
    renamed_dir = tmp_path / "renamed"
    renamed_dir.mkdir()
    shutil.copy(calc.pseudos["Si"].path, renamed_dir / "Si_renamed.UPF")
    renamed = PseudoLibrary([renamed_dir])
    renamed.refresh()
    found = PwCalculation.from_dict(data, calc.structure, renamed)  # found by md5
    assert found.pseudos["Si"].filename == "Si_renamed.UPF"
    with pytest.raises(PseudoError, match="is not in the library"):
        PwCalculation.from_dict(data, calc.structure, PseudoLibrary([]))
    other = calc.structure.replace(op="strain", cell=calc.structure.cell * 1.01)
    with pytest.raises(StructureError, match="belongs to structure"):
        PwCalculation.from_dict(data, other, lib)
