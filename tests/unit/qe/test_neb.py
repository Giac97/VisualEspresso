# SPDX-License-Identifier: GPL-3.0-or-later
"""neb.x (M6 WP5): checks, input, readers (the real ``h3-neb`` run) and diagnoses."""

import dataclasses
import re

import numpy as np
import pytest

from pwgui.core.qe.neb import (
    NebError,
    neb_issues,
    neb_text,
    parse_output,
    read_band,
    read_path,
    resumable_steps,
)
from pwgui.core.qe.options import NebOptions
from pwgui.core.qe.post_diagnose import diagnose_post
from pwgui.core.qe.schema.registry import load_schema
from pwgui.core.run.local import RunResult
from pwgui.core.structure.path import interpolate, match_final


@pytest.fixture
def calc(h3):
    return h3().root


@pytest.fixture
def last(calc):
    x = np.array(calc.structure.positions)
    x[:, 0] = (2.981, 3.75, 7.148)
    return calc.structure.with_positions(x)


def band(calc, last, images=5, method="linear"):
    return interpolate(calc.structure, last, images, method)


# ---------------------------------------------------------------------- input
def test_input_is_a_path_and_an_engine_with_every_image(calc, last) -> None:
    text = neb_text(calc, band(calc, last), NebOptions(images=5, max_steps=30))
    assert text == neb_text(calc, band(calc, last), NebOptions(images=5, max_steps=30))
    head, engine = text.split("BEGIN_ENGINE_INPUT")
    schema = load_schema("neb", "7.5").namelist("PATH")
    assert schema is not None
    values = dict(re.findall(r"^  (\w+) = (.+)$", head, flags=re.M))
    for name, value in values.items():
        variable = schema.get(name)
        assert variable is not None, name
        if variable.allowed_values:
            assert variable.canonical(value.strip("'")) is not None, (name, value)
    assert values["restart_mode"] == "'from_scratch'"
    assert values["CI_scheme"] == "'auto'"
    assert (values["num_of_images"], values["nstep_path"]) == ("5", "30")
    before, positions = engine.split("BEGIN_POSITIONS")
    assert "ATOMIC_POSITIONS" not in before
    assert "&SYSTEM" in before.upper()
    assert "K_POINTS" in before
    assert "CELL_PARAMETERS" in before
    assert positions.count("ATOMIC_POSITIONS") == 5
    names = re.findall(r"^(\w+)_IMAGE$", positions, flags=re.M)
    assert names == ["FIRST", *["INTERMEDIATE"] * 3, "LAST"]


def test_restart_counts_the_steps_already_done(calc, last) -> None:
    text = neb_text(calc, band(calc, last), NebOptions(max_steps=30, climbing=False), 12)
    assert "restart_mode = 'restart'" in text
    assert "nstep_path = 42" in text
    assert "CI_scheme = 'no-CI'" in text


def codes(calc, path, options=None) -> dict[str, str]:
    return {i.code: i.level for i in neb_issues(calc, path, options or NebOptions())}


def test_a_good_path_has_no_issues(calc, last) -> None:
    assert codes(calc, band(calc, last)) == {}


@pytest.mark.parametrize(
    ("options", "code"),
    [
        (NebOptions(images=3), "neb.images"),
        (NebOptions(fmax_ev_ang=0.0), "neb.fmax"),
        (NebOptions(max_steps=0), "neb.steps"),
    ],
)
def test_settings_neb_x_refuses(calc, options, code) -> None:
    assert codes(calc, None, options) == {code: "error"}
    assert codes(calc, None, NebOptions(images=4)) == {}


def test_equal_ends_are_an_error(calc) -> None:
    path = interpolate(calc.structure, calc.structure, 5)
    assert codes(calc, path)["neb.same_ends"] == "error"


def test_atoms_that_run_into_each_other_are_a_warning(calc) -> None:
    x = np.array(calc.structure.positions)
    x[0, 0] = 5.5  # through both others
    last = calc.structure.with_positions(x)
    assert codes(calc, band(calc, last, 7)) == {"neb.close_atoms": "warning"}


def test_fixed_coordinates_that_differ_are_a_warning(calc, last) -> None:
    fixed = np.zeros((3, 3), bool)
    fixed[0, 0] = True
    held = dataclasses.replace(calc, structure=calc.structure.with_fixed(fixed))
    assert codes(held, band(held, last)) == {"neb.fixed_differs": "warning"}
    fixed[:] = False
    fixed[1] = True  # does not move
    held = dataclasses.replace(calc, structure=calc.structure.with_fixed(fixed))
    assert codes(held, band(held, last)) == {}


# ---------------------------------------------------------------------- results
def test_the_band_of_a_real_run(post_run, calc, last) -> None:
    found = read_band(post_run("h3-neb") / "neb")
    assert found.steps == 20
    assert found.positions.shape == (5, 3, 3)
    np.testing.assert_allclose(found.positions[0], calc.structure.positions, atol=1e-5)
    np.testing.assert_allclose(
        found.positions[-1], match_final(calc.structure, last, True).positions, atol=1e-5
    )
    assert found.saddle == 2
    assert found.forward_ev == pytest.approx(0.1538, abs=2e-4)
    assert found.backward_ev == pytest.approx(0.1538, abs=2e-4)
    assert found.reaction_ev == pytest.approx(0.0, abs=1e-4)
    # H3 at its saddle: two equal bonds
    x = found.positions[2][:, 0]
    assert x[1] - x[0] == pytest.approx(x[2] - x[1], abs=2e-3)
    assert found.profile is not None
    assert found.profile[:, 1].max() == pytest.approx(found.forward_ev, abs=0.01)
    assert (found.coordinate[0], found.coordinate[-1]) == (0.0, 1.0)


def test_an_end_that_is_the_highest_is_no_barrier(post_run) -> None:
    found = read_band(post_run("h3-neb") / "neb")
    energies = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    assert dataclasses.replace(found, energies_ev=energies).saddle is None


def test_iterations(post_run) -> None:
    text = (post_run("h3-neb") / "neb" / "neb.out").read_text().splitlines()
    log = parse_output(text)
    assert [i.index for i in log.iterations] == list(range(1, 21))
    assert log.converged
    assert not log.out_of_steps
    last = log.iterations[-1]
    assert last.forward_ev == pytest.approx(0.153813)
    assert last.frozen == (True, False, False, False, True)
    assert last.error_ev_ang == pytest.approx(0.038784)  # the ends do not count
    assert log.text() == "path step 20, image 4, barrier 0.154 eV, error 0.039 eV/Å"
    # a resumed run repeats the step that was cut off
    cut = next(i for i, line in enumerate(text) if "iteration  12 -" in line)
    again = parse_output([*text[: cut + 3], *text[cut:]])
    assert [i.index for i in again.iterations] == list(range(1, 21))


def test_only_a_complete_path_can_be_resumed(post_run, tmp_path) -> None:
    good = post_run("h3-neb") / "neb" / "pwgui.path"
    assert resumable_steps(good, 5, 3) == 20
    assert resumable_steps(good, 7, 3) is None  # the number of images changed
    assert resumable_steps(tmp_path / "missing.path", 5, 3) is None
    cut = tmp_path / "pwgui.path"
    cut.write_text(good.read_text()[:1200])
    assert resumable_steps(cut, 5, 3) is None
    with pytest.raises(NebError, match="cannot read the path"):
        read_path(cut)


def test_files_of_different_paths_are_refused(post_run) -> None:
    directory = post_run("h3-neb") / "neb"
    data = directory / "pwgui.dat"
    data.write_text("".join(data.read_text().splitlines(keepends=True)[:-1]))
    with pytest.raises(NebError, match="different paths"):
        read_band(directory)


# ---------------------------------------------------------------------- diagnoses
def failed(tmp_path, text: str) -> RunResult:
    (tmp_path / "neb.out").write_text(text)
    return RunResult(
        workdir=tmp_path,
        status="failed",
        returncode=1,
        elapsed_s=1.0,
        command=(),
        stdout_path=tmp_path / "neb.out",
        stderr_path=tmp_path / "neb.err",
        xml_path=None,
        crash_message=None,
    )


def test_diagnoses(post_run, tmp_path) -> None:
    text = (post_run("h3-neb") / "neb" / "neb.out").read_text()
    assert diagnose_post(failed(tmp_path, text)) == []
    stopped = text.split("     neb: convergence achieved")[0]
    stopped += "     neb: reached the maximum number of steps\n"
    (found,) = diagnose_post(failed(tmp_path, stopped))
    assert found.code == "neb.not_converged"
    assert "0.039 eV/Å" in found.message
    lost = "     WARNING :  scf convergence NOT achieved on image   4\n"
    (found,) = diagnose_post(failed(tmp_path, text + lost))
    assert found.code == "neb.scf_not_converged"
