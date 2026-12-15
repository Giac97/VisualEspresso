# SPDX-License-Identifier: GPL-3.0-or-later
import dataclasses
import os
import shutil
from pathlib import Path

import pytest

from pwgui.core.qe.pseudos import (
    PseudoLibrary,
    common_directory,
    file_md5,
    library_hint,
    normalize_functional,
    read_upf_header,
    suggested_cutoffs,
)
from pwgui.errors import PseudoError


@pytest.fixture
def pseudo_dir(data_dir, tmp_path) -> Path:
    target = tmp_path / "pseudo"
    shutil.copytree(data_dir / "pseudos", target)
    return target


# ------------------------------------------------------------------ header reading
def test_v2_paw(data_dir) -> None:
    p = read_upf_header(data_dir / "pseudos" / "Si.pbe-n-kjpaw_psl.1.0.0.UPF")
    assert (p.element, p.pseudo_type, p.functional) == ("Si", "PAW", "PBE")
    assert p.functional_raw == "SLA  PW   PBX  PBC"
    assert p.relativistic == "scalar"
    assert p.z_valence == 4.0
    assert p.core_correction
    assert not p.has_so
    assert p.wfc_cutoff_ry == pytest.approx(43.74353992864)
    assert p.rho_cutoff_ry == pytest.approx(174.97415971460)
    assert p.upf_version == "2.0.1"
    assert p.library_hint == "pslibrary-1.0.0"
    assert p.describe() == "PAW · PBE · 4 e⁻ · 44/175 Ry"
    assert p.n_wfc == 2  # number_of_wfc: atomic wavefunctions (PP_CHI), what projwfc.x projects on


def test_oncv_radius_is_not_a_cutoff(data_dir) -> None:
    p = read_upf_header(data_dir / "pseudos" / "Si_ONCV_PBE-1.2.upf")
    assert p.pseudo_type == "NC"
    assert p.wfc_cutoff_ry is None
    assert p.rho_cutoff_ry is None  # header says 6.01: a radius in bohr, not Ry
    assert p.library_hint == "sg15-1.2"


def test_v1_header(data_dir) -> None:
    p = read_upf_header(data_dir / "pseudos" / "O.pz-us-v1.UPF")
    assert (p.element, p.pseudo_type, p.functional, p.upf_version) == ("O", "US", "LDA", "1")
    assert p.relativistic is None
    assert p.z_valence == 6.0
    assert (p.wfc_cutoff_ry, p.rho_cutoff_ry) == (30.0, 240.0)
    assert p.n_wfc == 2  # "Number of Wavefunctions, Number of Projectors"


def test_wavefunction_count_unknown_when_missing(data_dir) -> None:
    p = read_upf_header(data_dir / "pseudos" / "Fe.pbe-spn-rrkjus_psl.1.0.0.UPF")
    assert p.n_wfc is None  # not in this header: unknown, never 0


def test_zero_rho_and_full_relativistic(data_dir) -> None:
    us = read_upf_header(data_dir / "pseudos" / "Fe.pbe-spn-rrkjus_psl.1.0.0.UPF")
    assert (us.wfc_cutoff_ry, us.rho_cutoff_ry) == (64.0, None)
    so = read_upf_header(data_dir / "pseudos" / "Fe.rel-pbe-spn-kjpaw_psl.1.0.0.UPF")
    assert so.relativistic == "full"
    assert so.has_so


def test_header_stops_early(tmp_path) -> None:
    path = tmp_path / "Big.UPF"
    header = '<UPF version="2.0.1">\n<PP_HEADER element="Al" pseudo_type="NC" z_valence="3"/>\n'
    path.write_text(header + "<PP_MESH>" + "0.0 " * 2_000_000)  # ~8 MB of data after the header
    assert read_upf_header(path).element == "Al"


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ('<UPF version="2.0.1">\n</UPF>\n', "no complete PP_HEADER"),
        (
            '<UPF version="2.0.1"><PP_HEADER pseudo_type="XX" element="H" z_valence="1"/>',
            "pseudo_type",
        ),
        ('<UPF version="2.0.1"><PP_HEADER element="H" pseudo_type="NC"/>', "z_valence"),
        ("<PP_HEADER>\n 0\n H\n</PP_HEADER>\n", "malformed"),
    ],
)
def test_malformed(tmp_path, content, match) -> None:
    path = tmp_path / "bad.UPF"
    path.write_text(content)
    with pytest.raises(PseudoError, match=match):
        read_upf_header(path)


def test_missing_file(tmp_path) -> None:
    with pytest.raises(PseudoError, match="cannot read"):
        read_upf_header(tmp_path / "nope.UPF")


@pytest.mark.parametrize(
    ("raw", "label"),
    [
        (" SLA  PW   PBX  PBC", "PBE"),
        ("SLA PW PBE PBE", "PBE"),
        ("SLA PW PSX PSC", "PBEsol"),
        ("SLA PZ NOGX NOGC", "LDA"),
        ("sla+pw+pbx+pbc", "PBE"),
        ("PBE", "PBE"),
        ("pbesol", "PBEsol"),
        ("PBE0", "PBE0"),
        ("SLA PW RPB PBC", "revPBE"),
        ("XYZ ABC", None),
        ("", None),
    ],
)
def test_normalize_functional(raw, label) -> None:
    assert normalize_functional(raw) == label


@pytest.mark.parametrize(
    ("name", "hint"),
    [
        ("Si.pbe-n-kjpaw_psl.1.0.0.UPF", "pslibrary-1.0.0"),
        ("C.pbe-dojo04-standard.upf", "pseudo-dojo"),
        ("Si_ONCV_PBE-1.2.upf", "sg15-1.2"),
        ("O.pbe-rrkjus.UPF", None),
    ],
)
def test_library_hint(name, hint) -> None:
    assert library_hint(name) == hint


# ------------------------------------------------------------------ cutoffs
def test_suggested_cutoffs(data_dir) -> None:
    d = data_dir / "pseudos"
    si_paw = read_upf_header(d / "Si.pbe-n-kjpaw_psl.1.0.0.UPF")
    o_v1 = read_upf_header(d / "O.pz-us-v1.UPF")
    fe_us = read_upf_header(d / "Fe.pbe-spn-rrkjus_psl.1.0.0.UPF")
    si_nc = read_upf_header(d / "Si_ONCV_PBE-1.2.upf")
    s = suggested_cutoffs([si_paw, o_v1])
    assert (s.ecutwfc, s.ecutrho, s.missing) == (pytest.approx(43.7435, abs=1e-3), 240.0, ())
    # Fe US suggests only ecutwfc 64 → dual 8 → 512
    assert suggested_cutoffs([si_paw, fe_us]).ecutrho == 512.0
    with_nc = suggested_cutoffs([si_paw, si_nc], fallback=(50.0, 200.0))
    assert with_nc.missing == ("Si_ONCV_PBE-1.2.upf",)
    assert (with_nc.ecutwfc, with_nc.ecutrho) == (50.0, 200.0)
    assert suggested_cutoffs([], fallback=(40.0, 100.0)).ecutrho == 160.0  # ≥ 4 × ecutwfc
    nc_default = suggested_cutoffs([si_nc])
    assert (nc_default.ecutwfc, nc_default.ecutrho) == (60.0, 240.0)


def test_common_directory(pseudo_dir, tmp_path) -> None:
    lib = PseudoLibrary([pseudo_dir])
    lib.refresh()
    si, na = lib.choose("Si"), lib.choose("Na")
    assert si is not None
    assert na is not None
    assert common_directory([si, na]) == pseudo_dir.resolve()
    moved = dataclasses.replace(na, path=tmp_path / na.filename)
    assert common_directory([si, moved]) is None


# ------------------------------------------------------------------ library
def test_refresh_index_and_errors(pseudo_dir) -> None:
    lib = PseudoLibrary([pseudo_dir])
    report = lib.refresh()
    assert len(report.added) == 6
    assert [p.name for p, _ in report.errors] == ["broken.UPF"]
    assert lib.elements() == ["Fe", "Na", "O", "Si"]
    assert [p.filename for p in lib.for_element("si")] == [
        "Si.pbe-n-kjpaw_psl.1.0.0.UPF",
        "Si_ONCV_PBE-1.2.upf",
    ]
    assert [p.filename for p in lib.for_element("Fe", relativistic="full")] == [
        "Fe.rel-pbe-spn-kjpaw_psl.1.0.0.UPF"
    ]
    assert lib.for_element("O", functional="PBE") == []
    assert "6 added" in report.summary()
    assert "1 unreadable" in report.summary()


def test_refresh_is_incremental_and_cached(pseudo_dir, tmp_path) -> None:
    cache = tmp_path / "cache" / "pseudos.json"
    lib = PseudoLibrary([pseudo_dir], cache=cache)
    lib.refresh()
    assert cache.exists()
    again = PseudoLibrary([pseudo_dir], cache=cache)
    assert len(again) == 6  # loaded from cache, before refresh
    report = again.refresh()
    assert (report.unchanged, report.added) == (6, [])
    target = pseudo_dir / "Na.pbe-spn-kjpaw_psl.1.0.0.UPF"
    target.write_text(target.read_text().replace('z_valence="9.0"', 'z_valence="1.0"'))
    os.utime(target, ns=(1, 1))
    (pseudo_dir / "O.pz-us-v1.UPF").unlink()
    report = again.refresh()
    assert [p.name for p in report.updated] == [target.name]
    assert [p.name for p in report.removed] == ["O.pz-us-v1.UPF"]
    assert again.get(target.name).z_valence == 1.0


def test_corrupt_cache_is_ignored(pseudo_dir, tmp_path, caplog) -> None:
    cache = tmp_path / "pseudos.json"
    cache.write_text("{not json")
    lib = PseudoLibrary([pseudo_dir], cache=cache)
    assert len(lib) == 0
    assert "Ignoring unreadable" in caplog.text
    assert len(lib.refresh().added) == 6


def test_choose_is_deterministic(pseudo_dir) -> None:
    lib = PseudoLibrary([pseudo_dir])
    lib.refresh()
    si = lib.choose("Si")
    assert si is not None
    assert si.filename == "Si.pbe-n-kjpaw_psl.1.0.0.UPF"  # has cutoffs, PAW
    fe = lib.choose("Fe")
    assert fe is not None
    assert fe.filename == "Fe.pbe-spn-rrkjus_psl.1.0.0.UPF"  # scalar-relativistic before SO
    o = lib.choose("O", functional="PBE")
    assert o is not None
    assert o.functional == "LDA"  # only candidate, despite the functional
    assert lib.choose("Au") is None


def test_get_by_name_and_md5(pseudo_dir, tmp_path) -> None:
    cache = tmp_path / "pseudos.json"
    lib = PseudoLibrary([pseudo_dir], cache=cache)
    lib.refresh()
    path = pseudo_dir / "Na.pbe-spn-kjpaw_psl.1.0.0.UPF"
    digest = file_md5(path)
    assert lib.get(path.name).path == path.resolve()
    assert lib.get(digest).filename == path.name
    assert PseudoLibrary([pseudo_dir], cache=cache).get(path.name).md5 == digest  # cached
    with pytest.raises(PseudoError, match="not in the library"):
        lib.get("Xx.UPF")


def test_first_directory_wins(pseudo_dir, tmp_path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(pseudo_dir / "Na.pbe-spn-kjpaw_psl.1.0.0.UPF", other)
    lib = PseudoLibrary([other, pseudo_dir])
    lib.refresh()
    assert lib.get("Na.pbe-spn-kjpaw_psl.1.0.0.UPF").path.parent == other.resolve()
    assert len(lib.for_element("Na")) == 2


def test_missing_directories_are_skipped(tmp_path) -> None:
    lib = PseudoLibrary([tmp_path / "missing"])
    assert lib.refresh().summary().startswith("0 added")


@pytest.mark.skipif(
    not os.environ.get("PWGUI_TEST_PSEUDO_DIR"), reason="PWGUI_TEST_PSEUDO_DIR not set"
)
def test_real_pseudo_dir_parses() -> None:
    lib = PseudoLibrary([Path(os.environ["PWGUI_TEST_PSEUDO_DIR"])])
    report = lib.refresh()
    assert report.errors == []
    assert len(lib) > 0
