# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest
from ase.build import bulk

from pwgui.core.structure.model import Structure, check_kind, element_of_kind
from pwgui.errors import StructureError


@pytest.fixture
def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


def test_basic_properties(si: Structure) -> None:
    assert si.nat == 2
    assert si.formula == "Si2"
    assert si.kinds == ("Si", "Si")
    assert si.species == ["Si"]
    assert si.kind_table() == {"Si": "Si"}
    assert si.volume == pytest.approx(5.431**3 / 4)
    assert si.density == pytest.approx(2.329, abs=0.002)  # g/cm³
    assert si.cellpar()[3] == pytest.approx(60.0)
    assert si.fixed is not None
    assert not si.fixed.any()


def test_immutable(si: Structure) -> None:
    with pytest.raises(ValueError, match="read-only"):
        si.positions[0, 0] = 1.0
    with pytest.raises(AttributeError):
        si.label = "x"  # type: ignore[misc]
    with pytest.raises(TypeError):
        si.provenance["parent"] = "x"  # type: ignore[index]


def test_from_ase_copies(si: Structure) -> None:
    atoms = bulk("Si", "diamond", a=5.431)
    s = Structure.from_ase(atoms)
    atoms.positions[0, 0] = 9.0
    assert s.positions[0, 0] == 0.0
    out = s.to_ase()
    out.positions[0, 0] = 9.0
    assert s.positions[0, 0] == 0.0


def test_id_is_content_hash(si: Structure) -> None:
    same = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="other label")
    assert same.id == si.id
    assert same == si
    noisy = si.replace(op="noise", positions=si.positions + 1e-11)
    assert noisy.id == si.id
    moved = si.replace(op="move", positions=si.positions + 1e-4)
    assert moved.id != si.id
    assert si.with_kinds(["Si1", "Si2"]).id != si.id
    assert si.with_magmoms([0.0, 0.0]).id != si.id
    assert len({si, same, moved}) == 2


def test_replace_records_parent(si: Structure) -> None:
    child = si.replace(op="strain", cell=si.cell * 1.01)
    assert child.provenance == {"parent": si.id, "op": "strain"}
    assert child.label == si.label
    with pytest.raises(TypeError, match="Unknown Structure fields"):
        si.replace(op="x", colour="red")


def test_replace_numbers_relabels(si: Structure) -> None:
    ge = si.with_kinds(["Si1", "Si2"]).replace(op="substitute", numbers=[32, 32])
    assert ge.kinds == ("Ge", "Ge")


@pytest.mark.parametrize(
    ("label", "element"),
    [
        ("Fe", "Fe"),
        ("Fe1", "Fe"),
        ("fe2", "Fe"),
        ("C", "C"),
        ("C1", "C"),
        ("C_h", "C"),
        ("Co", "Co"),
        ("Ch", "C"),
        ("O-a", "O"),
        ("X", None),
        ("1C", None),
        ("", None),
    ],
)
def test_element_of_kind(label: str, element: str | None) -> None:
    assert element_of_kind(label) == element


@pytest.mark.parametrize(
    ("label", "element"), [("Fe1", "Fe"), ("C_h", "C"), ("Ca", "Ca"), ("O", "O")]
)
def test_valid_kinds(label: str, element: str) -> None:
    check_kind(label, element)


@pytest.mark.parametrize(
    ("label", "element", "match"),
    [
        ("Fe12", "Fe", "1 to 3 characters"),
        ("Co", "C", "read by QE as Co"),
        ("Fe1", "Co", "read by QE as Fe"),
        ("C12", "C", "one digit or letter"),
        ("", "C", "1 to 3 characters"),
    ],
)
def test_invalid_kinds(label: str, element: str, match: str) -> None:
    with pytest.raises(StructureError, match=match):
        check_kind(label, element)


def test_invariants() -> None:
    cell = np.eye(3) * 3
    with pytest.raises(StructureError, match="singular"):
        Structure(cell=np.zeros((3, 3)), positions=[[0, 0, 0]], numbers=[1])
    with pytest.raises(StructureError, match="positions has shape"):
        Structure(cell=cell, positions=[[0, 0, 0]], numbers=[1, 1])
    with pytest.raises(StructureError, match="2 species labels for 1 atoms"):
        Structure(cell=cell, positions=[[0, 0, 0]], numbers=[1], kinds=("H", "H"))
    with pytest.raises(StructureError, match="at least one atom"):
        Structure(cell=cell, positions=np.zeros((0, 3)), numbers=[])
    with pytest.raises(StructureError, match="magmoms"):
        Structure(cell=cell, positions=[[0, 0, 0]], numbers=[1], magmoms=[1.0, 2.0])


def test_kinds_from_magmoms() -> None:
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True) * (2, 1, 1)
    atoms.set_initial_magnetic_moments([2.0, -2.0, 2.05, -1.98])
    s = Structure.from_ase(atoms)
    afm = s.with_kinds_from_magmoms(tol=0.1)
    assert afm.kinds == ("Fe1", "Fe2", "Fe1", "Fe2")
    assert afm.provenance["op"] == "kinds_from_magmoms"
    assert s.with_kinds_from_magmoms(tol=5.0) is s  # one group: unchanged
    nonmag = Structure.from_ase(bulk("Si", "diamond", a=5.431))
    assert nonmag.with_kinds_from_magmoms() is nonmag


def test_kinds_from_magmoms_limit() -> None:
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True) * (5, 1, 1)
    atoms.set_initial_magnetic_moments(np.arange(10, dtype=float))
    with pytest.raises(StructureError, match="at most 9"):
        Structure.from_ase(atoms).with_kinds_from_magmoms(tol=0.1)


def test_to_ase_round_trip_keeps_everything() -> None:
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms.set_initial_magnetic_moments([2.0, -2.0])
    s = Structure.from_ase(atoms).with_kinds_from_magmoms()
    fixed = np.array([[True, False, True], [False, False, False]])
    s = s.replace(op="fix", fixed=fixed)
    back = Structure.from_ase(s.to_ase())
    assert back == s
    assert back.kinds == ("Fe1", "Fe2")


def test_dict_round_trip_is_exact() -> None:
    import json

    import numpy as np
    from ase.build import bulk

    from pwgui.core.structure.model import Structure
    from pwgui.errors import StructureError

    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms.rattle(1e-3, seed=4)
    atoms.set_initial_magnetic_moments([2.2, -2.2])
    s = (
        Structure.from_ase(atoms, label="Fe AFM")
        .with_kinds_from_magmoms()
        .replace(
            op="fix", fixed=[[True, False, False], [False, False, False]], pbc=(True, True, False)
        )
    )
    data = json.loads(json.dumps(s.to_dict()))
    t = Structure.from_dict(data)
    assert t.id == s.id
    assert np.array_equal(t.positions, s.positions)  # exact, not just within the id rounding
    assert (t.label, t.kinds, t.pbc) == (s.label, s.kinds, s.pbc)
    assert dict(t.provenance) == dict(s.provenance)
    assert Structure.from_dict(Structure.from_ase(bulk("Si")).to_dict()).fixed.any() == False  # noqa: E712
    with pytest.raises(StructureError, match="newer version"):
        Structure.from_dict({**data, "format": 99})
    with pytest.raises(StructureError, match="Malformed"):
        Structure.from_dict({"format": 1, "cell": []})
