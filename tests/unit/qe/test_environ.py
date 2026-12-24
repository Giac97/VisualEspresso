# SPDX-License-Identifier: GPL-3.0-or-later
"""Environ (M6 WP6): its input, what it cannot do, its output, and which pw.x has it."""

import dataclasses

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111

from pwgui.config import Config
from pwgui.core.codes.detect import missing_message, probe_version
from pwgui.core.codes.registry import program
from pwgui.core.qe.environ import (
    EnvironError,
    cavity_model,
    centred,
    environ_issues,
    environ_text,
    read_terms,
    solvated,
    unsupported,
)
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec, build_command
from pwgui.core.structure.model import Structure

from ...conftest import DATA


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos-metal", DATA / "pseudos-nc"])
    library.refresh()
    return library


def calc_for(lib, atoms, **options):
    s = Structure.from_ase(atoms)
    pseudos = {el: lib.for_element(el)[0] for el in set(s.symbols)}
    return build_pw(s, pseudos, CalcOptions(**options))


def molecule(cell=(10.0, 10.0, 10.0), pbc=False):
    atoms = Atoms("H2", [[0, 0, 0], [0, 0, 0.74]], cell=cell, pbc=pbc)
    atoms.center()
    return atoms


def slab(vacuum=8.0):
    atoms = fcc111("Al", (1, 1, 3), a=4.05, vacuum=vacuum)
    atoms.pbc = (True, True, False)
    return atoms


def codes(calc, **post):
    return {i.code for i in environ_issues(calc, PostOptions(**post))}


def values(text: str) -> dict[str, str]:
    return dict(line.strip().split(" = ") for line in text.splitlines() if " = " in line)


def test_what_can_be_solvated(lib) -> None:
    assert unsupported(calc_for(lib, molecule())) is None
    assert unsupported(calc_for(lib, slab())) is None
    refused = {
        "environ.bulk": calc_for(lib, bulk("Al", "fcc", a=4.05)),
        "environ.wire": calc_for(lib, molecule(pbc=(False, False, True))),
        "environ.cubic": calc_for(lib, molecule(cell=(10.0, 10.0, 12.0))),
        "environ.charged_slab": calc_for(lib, slab(), charge=1.0),
        "environ.noncollinear": calc_for(lib, molecule(), spin="noncollinear"),
    }
    for code, calc in refused.items():
        issue = unsupported(calc)
        assert issue is not None, code
        assert (issue.code, issue.level) == (code, "error")
        assert codes(calc) == {code}
    tilted = slab()
    cell = np.array(tilted.cell)
    cell[2, 0] += 0.5
    tilted.set_cell(cell)
    issue = unsupported(calc_for(lib, tilted))
    assert issue is not None
    assert issue.code == "environ.axis"


def test_imported_structures_are_told_by_their_vacuum(lib) -> None:
    """A CIF or a pw.x input is periodic in every direction."""
    box = calc_for(lib, molecule(pbc=True))
    assert unsupported(box) is None
    assert values(environ_text(box, PostOptions()))["pbc_dim"] == "0"
    surface = slab()
    surface.pbc = True
    imported = calc_for(lib, surface)
    assert unsupported(imported) is None
    assert environ_text(imported, PostOptions()) == environ_text(
        calc_for(lib, slab()), PostOptions()
    )


def test_settings_are_checked(lib) -> None:
    calc = calc_for(lib, molecule())
    assert codes(calc) == set()
    assert codes(calc, solvent_permittivity=0.5) == {"environ.permittivity", "environ.cavity_terms"}
    assert codes(calc, solvent_model="pcm") == {"environ.model"}
    assert codes(calc, solvent_permittivity=36.0) == {"environ.cavity_terms"}
    own = {"solvent_surface_tension": 20.0, "solvent_pressure": 0.0}
    assert codes(calc, solvent_permittivity=36.0, **own) == set()
    assert codes(calc_for(lib, slab()), solvent_permittivity=36.0) == set()
    assert codes(calc_for(lib, molecule(cell=(7.0,) * 3))) == {"environ.vacuum"}
    assert codes(calc_for(lib, slab(vacuum=3.0))) == {"environ.vacuum"}


def test_the_cavity_follows_the_system(lib) -> None:
    water = values(environ_text(calc_for(lib, molecule()), PostOptions()))
    assert water["solvent_mode"] == "'ionic'"  # soft spheres: the SCF converges
    assert (water["alpha"], water["env_surface_tension"]) == ("1.12", "50")
    assert (water["env_static_permittivity"], water["pbc_dim"]) == ("78.3", "0")
    anion = values(environ_text(calc_for(lib, molecule(), charge=-1.0), PostOptions()))
    assert anion["alpha"] == "0.98"
    dense = PostOptions(solvent_model="sccs")
    cation = values(environ_text(calc_for(lib, molecule(), charge=1.0), dense))
    assert (cation["rhomax"], cation["env_pressure"]) == ("0.0035", "0.125")
    surface = values(environ_text(calc_for(lib, slab()), PostOptions()))
    assert surface["solvent_mode"] == "'full'"  # from the density, with the core electrons
    assert (surface["pbc_dim"], surface["pbc_axis"]) == ("2", "3")
    assert surface["env_surface_tension"] == "0"  # fitted to molecules, not to surfaces
    assert cavity_model(calc_for(lib, slab()), PostOptions(solvent_model="sscs")) == "sscs"
    # Environ's own presets would replace every number without a word
    assert all(v["environ_type"] == "'input'" for v in (water, anion, cation, surface))


def test_vacuum_differs_in_the_solvent_only(lib) -> None:
    calc = calc_for(lib, molecule())
    solvent = values(environ_text(calc, PostOptions()))
    vacuum = values(environ_text(calc, PostOptions(), vacuum=True))
    changed = {k for k in solvent if solvent[k] != vacuum[k]}
    assert changed == {"env_static_permittivity", "env_surface_tension", "env_pressure"}
    assert vacuum["env_static_permittivity"] == "1"


def test_the_runs_leave_other_corrections_out(lib) -> None:
    calc = calc_for(lib, slab(), dipole_correction="on")
    assert calc.get("system", "edir") is not None
    run = solvated(calc)
    assert run.get("control", "tefield") is None
    assert run.get("control", "dipfield") is None
    assert all(run.get("system", k) is None for k in ("edir", "emaxpos", "eopreg", "eamp"))
    assert run.get("system", "ecutwfc") == calc.get("system", "ecutwfc")
    assert run.get("control", "calculation") == "scf"
    relaxed = solvated(calc, relax=True)
    assert relaxed.get("control", "calculation") == "relax"
    assert relaxed.get("control", "forc_conv_thr") == pytest.approx(7.78e-4, rel=0.01)
    assert solvated(calc, relax=True, fmax_ry=1e-4).get("control", "forc_conv_thr") == 1e-4


def test_a_slab_is_centred(lib) -> None:
    middle = Structure.from_ase(slab())
    assert centred(middle) is middle
    edge = slab()
    edge.positions[:, 2] -= edge.positions[1, 2]  # the slab crosses the cell's boundary
    moved = centred(Structure.from_ase(edge))
    z = moved.scaled_positions[:, 2]
    assert z.min() > 0.2
    assert z.max() < 0.8
    assert np.ptp(z) == pytest.approx(np.ptp(middle.scaled_positions[:, 2]))
    box = Structure.from_ase(molecule())
    assert centred(box) is box


def test_read_terms(post_run, tmp_path) -> None:
    steps = post_run("h2o-solvation")
    terms = read_terms(steps / "solvent" / "pw-environ.out")
    assert terms.embedding_ev < -0.2
    assert terms.cavitation_ev > 0 > terms.pressure_ev
    vacuum = read_terms(steps / "solvvac" / "pw-environ.out")
    assert vacuum.cavitation_ev == vacuum.pressure_ev == 0
    with pytest.raises(EnvironError, match="without Environ"):
        read_terms(steps / "scf" / "pw.out")
    with pytest.raises(EnvironError, match="cannot read"):
        read_terms(tmp_path / "missing.out")


def test_only_a_build_with_environ_counts(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))

    def pw(where: str, text: str):
        path = tmp_path / where / "pw.x"
        path.parent.mkdir()
        path.write_text(f"#!/bin/sh\n# {text}\n")
        path.chmod(0o755)
        return path

    usual = Config(qe_bin_dir=pw("usual", "plain").parent)
    assert usual.find_executable("pw.x") is not None
    assert usual.find_executable("pw-environ.x") is None
    assert "built with Environ not found" in missing_message(usual, "pw-environ.x")
    both = pw("both", "Environ Setup Summary")
    assert Config(qe_bin_dir=both.parent).find_executable("pw-environ.x") == both
    # a directory set for Environ is taken at its word (its pw.x may be a wrapper script)
    own = dataclasses.replace(usual, environ_bin_dir=usual.qe_bin_dir, mpirun="mpirun")
    assert build_command(own, "pw-environ.x", RunSpec(nprocs=2), "a.in", ("--environ",)) == [
        "mpirun", "-np", "2", str(tmp_path / "usual" / "pw.x"), "--environ", "-in", "a.in"
    ]  # fmt: skip
    both.write_text("#!/bin/sh\necho '  Program PWSCF v.7.5 starts on'\n")
    version = probe_version("environ", both)
    assert version is not None
    assert version.version == "in QE 7.5"
    assert program("pw-environ.x").done_marker == "Environ routines"
