# SPDX-License-Identifier: GPL-3.0-or-later
"""ph.x, q2r.x and matdyn.x (M6 WP1): restrictions, inputs, readers and thermodynamics."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk, molecule

from pwgui.core.qe import phonon
from pwgui.core.qe.kpath import KPath, kpath
from pwgui.core.qe.kpoints import KGamma
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.phonon import PhononError
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import HubbardSpec
from pwgui.core.qe.validate import has_errors
from pwgui.core.structure.model import Structure

DATA = Path(__file__).parents[2] / "data"
PAW = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si(lib, structure=None, **options):
    s = structure or Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    options.setdefault("occupations", "fixed")
    return build_pw(s, dict.fromkeys(s.species, lib.get(PAW)), CalcOptions(**options))


def codes(calc, post=None) -> set[str]:
    return {i.code for i in phonon.phonon_issues(calc, post or PostOptions())}


# ---------------------------------------------------------------------- setup
def test_an_insulator_has_no_issues(lib) -> None:
    assert codes(si(lib)) == set()
    assert codes(si(lib), PostOptions(phonon_mixing=0.3)) == set()
    assert codes(si(lib, spin="soc")) <= {"pseudo.spinorbit_needs_full"}  # not magnetic


@pytest.mark.parametrize(
    ("options", "code"),
    [
        ({"kpoints": KGamma()}, "phonon.gamma"),
        (
            {"spin": "noncollinear", "per_kind": {"starting_magnetization": {"Si": 0.4}}},
            "phonon.noncollinear",
        ),
        ({"functional": "HSE"}, "phonon.hybrid"),
        ({"functional": "SCAN"}, "phonon.meta_gga"),
        ({"occupations": "tetrahedra_opt"}, "phonon.metal"),
        ({"occupations": "smearing"}, "phonon.metal"),
        ({"vdw": "ts-vdw"}, "phonon.ts_vdw"),
        ({"overrides": {"system": {"occupations": "tetrahedra"}}}, "phonon.tetrahedra"),
        ({"overrides": {"system": {"occupations": "from_input"}}}, "phonon.occupations"),
        (
            {"overrides": {"system": {"constrained_magnetization": "total"}}},
            "phonon.constrained",
        ),
        (
            {
                "occupations": "smearing",
                "spin": "collinear",
                "overrides": {"system": {"tot_magnetization": 1.0}},
            },
            "phonon.two_fermi",
        ),
        ({"hubbard": HubbardSpec("ortho-atomic", {("Si", "3p"): 2.0})}, "phonon.projector"),
        (
            {"hubbard": HubbardSpec("atomic", {("Si", "3p"): 2.0, ("Si", "3s"): 1.0})},
            "phonon.two_channels",
        ),
    ],
)
def test_ph_restrictions(lib, options, code) -> None:
    assert code in codes(si(lib, **options))


def test_what_is_allowed(lib) -> None:
    metal = phonon.phonon_issues(si(lib, occupations="tetrahedra_opt"), PostOptions())
    assert not has_errors(metal)  # a warning only: no LO-TO splitting
    assert codes(si(lib, hubbard=HubbardSpec("atomic", {("Si", "3p"): 2.0}))) == set()
    # a fixed magnetization has two Fermi energies only with broadened occupations
    fixed = si(lib, spin="collinear", overrides={"system": {"tot_magnetization": 0.0}})
    assert "phonon.two_fermi" not in codes(fixed)
    assert codes(si(lib, vdw="dft-d3")) == set()


def test_molecules_and_layers(lib) -> None:
    atoms = molecule("SiH4")[[0]]
    atoms.center(vacuum=5.0)
    assert "phonon.molecule" in codes(si(lib, Structure.from_ase(atoms)))
    layer = bulk("Si", "diamond", a=5.431)
    layer.pbc = (True, True, False)
    s = Structure.from_ase(layer)
    assert "phonon.cutoff_2d" in codes(si(lib, s))
    cut = si(lib, s, overrides={"system": {"assume_isolated": "2D"}})
    assert "phonon.cutoff_2d" not in codes(cut)
    assert "loto_2d = .true." in phonon.q2r_text(cut, PostOptions(), "../ph")
    assert "loto_2d = .true." in phonon.dos_text(cut, PostOptions(), "../q2r")
    assert "loto_2d" not in phonon.q2r_text(si(lib), PostOptions(), "../ph")


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"phonon_qspacing": 0.0}, "phonon.qspacing"),
        ({"phonon_dos_qspacing": -1.0}, "phonon.dos_qspacing"),
        ({"phonon_tr2": 0.0}, "phonon.tr2"),
        ({"phonon_asr": "one-dim"}, "phonon.asr"),
        ({"phonon_mixing": 1.5}, "phonon.mixing"),
        ({"phonon_mixing": 0.0}, "phonon.mixing"),
    ],
)
def test_phonon_settings(lib, change, code) -> None:
    assert codes(si(lib), PostOptions(**change)) == {code}


def test_the_scf_converges_tightly(lib) -> None:
    root = phonon.phonon_root(si(lib))
    assert root.get("electrons", "conv_thr") == phonon.SCF_CONV_THR_RY
    tighter = si(lib, overrides={"electrons": {"conv_thr": 1e-14}})
    assert phonon.phonon_root(tighter) is tighter


# ---------------------------------------------------------------------- inputs
def test_ph_input(lib) -> None:
    text = phonon.ph_text(si(lib), PostOptions(phonon_qspacing=0.6), "../scf/out")
    lines = text.splitlines()
    assert lines[0].startswith("Phonons")  # ph.x reads a title line first
    assert lines[1] == "&INPUTPH"
    for part in ("outdir = '../scf/out'", "nq1 = 4", "ldisp = .true.", "tr2_ph = 1.0d-14"):
        assert part in text
    extra = phonon.ph_text(si(lib), PostOptions(), "out", {"alpha_mix(1)": 0.3})
    assert "alpha_mix(1) = 0.3" in extra
    with pytest.raises(PhononError):
        phonon.ph_text(si(lib), PostOptions(), "out", {"FILDYN": "x"})


def test_the_sum_rule_is_the_same_in_both_programs(lib) -> None:
    post = PostOptions(phonon_asr="simple")
    calc = si(lib)
    path = kpath(calc.structure, 5.0)
    assert "zasr = 'simple'" in phonon.q2r_text(calc, post, "../ph")
    assert "\n  asr = 'simple'" in phonon.dispersion_text(calc, post, "../q2r", path)
    assert "\n  asr = 'simple'" in phonon.dos_text(calc, post, "../q2r")


def test_gamma_is_listed_for_each_side() -> None:
    """matdyn.x takes the LO-TO direction at Γ from the previous q-point, or from the next one
    if the previous is Γ: X-Γ|Γ-L needs it twice, and Γ after a break a copy to skip."""
    s = Structure.from_ase(bulk("MgO", "rocksalt", a=4.21))
    points = phonon.dispersion_points(kpath(s, 5.0, "XGL"))
    zero = np.flatnonzero(np.all(points.q == 0, axis=1))
    assert len(zero) == 2
    assert zero[1] == zero[0] + 1
    assert points.keep.all()
    assert points.distances[zero[0]] == points.distances[zero[1]]

    points = phonon.dispersion_points(kpath(s, 5.0, "GX,GL"))
    zero = np.flatnonzero(np.all(points.q == 0, axis=1))
    assert zero[0] == 0  # the first point: matdyn.x looks at the next one
    assert list(points.keep[zero]) == [True, False, True]
    assert list(points.segments[zero]) == [0, 1, 1]

    # the end of the path: the direction it came from
    points = phonon.dispersion_points(kpath(s, 5.0, "XG"))
    assert np.count_nonzero(np.all(points.q == 0, axis=1)) == 1


# ---------------------------------------------------------------------- results (real QE 7.5)
def test_si_frequencies(post_run) -> None:
    steps = post_run("si-phonons")
    frequencies = phonon.read_frequencies(steps / "phbands" / "pwgui.modes")
    path = KPath.from_dict(json.loads((steps / "phbands" / "kpath.json").read_text()))
    points = phonon.dispersion_points(path)
    assert frequencies.shape == (len(points.q), 6)
    assert frequencies[0] == pytest.approx([0, 0, 0, 517.206, 517.206, 517.206], abs=0.01)
    x = path.ticks()[1]
    assert x[1] == "X"
    at_x = frequencies[int(np.argmin(np.abs(points.distances - x[0])))]
    assert at_x == pytest.approx([121.5, 121.5, 406.6, 406.6, 455.9, 455.9], abs=0.1)


def test_si_dielectric(post_run) -> None:
    result = phonon.read_dielectric(post_run("si-phonons") / "q2r" / "pwgui.fc")
    assert result is not None
    assert result.epsilon == pytest.approx(18.9404 * np.eye(3), abs=1e-3)
    assert result.born == pytest.approx(np.zeros((2, 3, 3)), abs=1e-6)


def test_a_metal_has_no_dielectric_tensor(post_run, tmp_path) -> None:
    lines = (post_run("si-phonons") / "q2r" / "pwgui.fc").read_text().splitlines()
    i = next(i for i, line in enumerate(lines) if line.split()[0] == "T")
    metal = tmp_path / "metal.fc"
    metal.write_text("\n".join([*lines[:i], " F", *lines[i + 12 :]]))
    assert phonon.read_dielectric(metal) is None
    metal.write_text("\n".join(lines[: i + 4]))  # cut short
    with pytest.raises(PhononError):
        phonon.read_dielectric(metal)


def test_si_thermodynamics(post_run) -> None:
    dos = phonon.read_phonon_dos(post_run("si-phonons") / "phdos" / "pwgui.phdos")
    assert dos.partial.shape[1] == 2
    assert np.trapezoid(dos.total, dos.frequencies) == pytest.approx(6, rel=0.01)
    t = phonon.thermodynamics(dos, [0, 300, 3000])
    # 62 meV per atom; at 300 K C_v = 19.8 J/(mol K) per atom (experiment ≈ 19.8)
    assert t.zero_point / 2 == pytest.approx(0.0620, abs=2e-4)
    per_atom = 96485.332 / 2
    assert t.heat_capacity[1] * per_atom == pytest.approx(19.78, abs=0.05)
    assert t.heat_capacity[2] * per_atom == pytest.approx(3 * 8.314, rel=0.005)  # Dulong-Petit
    assert t.heat_capacity[0] == t.entropy[0] == 0
    assert t.free_energy[0] == t.energy[0] == t.zero_point
    assert t.free_energy == pytest.approx(t.energy - t.temperatures * t.entropy)


def test_thermodynamics_of_an_einstein_crystal() -> None:
    """One narrow peak against the closed form, and S = -dF/dT."""
    x = np.linspace(190, 210, 201)
    peak = np.exp(-(((x - 200) / 0.5) ** 2))
    dos = phonon.PhononDos(x, peak, peak[:, None])
    t = phonon.thermodynamics(dos, [299.5, 300.0, 300.5])
    e = 200 * phonon.CM1_EV
    kt = 8.617333262e-5 * 300
    assert t.free_energy[1] == pytest.approx(
        3 * (e / 2 + kt * np.log(1 - np.exp(-e / kt))),
        abs=5e-7,  # the peak has a width
    )
    assert t.entropy[1] == pytest.approx(-(t.free_energy[2] - t.free_energy[0]), rel=1e-5)
    assert t.heat_capacity[1] == pytest.approx(t.energy[2] - t.energy[0], rel=1e-5)


def test_imaginary_modes_have_no_free_energy(post_run) -> None:
    dos = phonon.read_phonon_dos(post_run("si-phonons") / "phdos" / "pwgui.phdos")
    assert phonon.imaginary_weight(dos) == 0
    unstable = dataclasses.replace(dos, frequencies=dos.frequencies - 150)
    assert phonon.imaginary_weight(unstable) > phonon.MAX_IMAGINARY_WEIGHT
    with pytest.raises(PhononError):
        phonon.thermodynamics(unstable, [300])


def test_unreadable_files(tmp_path) -> None:
    bad = tmp_path / "x"
    for read in (phonon.read_frequencies, phonon.read_phonon_dos, phonon.read_dielectric):
        with pytest.raises(PhononError):
            read(tmp_path / "missing")
        bad.write_text("fake\n")
        with pytest.raises(PhononError):
            read(bad)


def test_charge_sum(tmp_path) -> None:
    """Before the sum rule, from the first output of a resumed run; none for a metal."""
    assert phonon.charge_sum(tmp_path) is None
    (tmp_path / "ph.out").write_text("     no charges in the resumed run\n")
    assert phonon.charge_sum(tmp_path) is None
    head = "     Effective charges (d Force / dE) in cartesian axis {} acoustic sum rule applied"
    rows = "     atom    1  Na    Mean Z*:        {}\n     atom    2  Cl    Mean Z*: {}\n"
    (tmp_path / "ph.1.out").write_text(
        head.format("without") + " (asr)\n" + rows.format("1.30000", "-1.10000")
        + head.format("with") + " (asr)\n" + rows.format("1.20000", "-1.20000")
    )  # fmt: skip
    assert phonon.charge_sum(tmp_path) == pytest.approx(0.1)


def test_mixing_is_written_only_when_set() -> None:
    assert phonon.scf_values(PostOptions()) == {"tr2_ph": 1e-14}
    assert phonon.scf_values(PostOptions(phonon_mixing=0.3))["alpha_mix(1)"] == 0.3
