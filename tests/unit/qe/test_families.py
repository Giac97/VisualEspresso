# SPDX-License-Identifier: GPL-3.0-or-later
"""Pseudopotential families (WP8): shipped SSSP metadata, downloaded PseudoDojo metadata,
library coverage by md5, selection, cutoffs and validation. Families in these tests are
synthetic, built from the synthetic UPF fixtures (never real pseudopotential files)."""

import dataclasses
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.core.qe import families
from pwgui.core.qe.families import (
    FAMILIES,
    FamilyEntry,
    FamilyError,
    PseudoFamily,
    coverage,
    default_family,
    family_available,
    family_issues,
    family_spec,
    fetch_family_metadata,
    load_family,
    parse_djrepo_archive,
    parse_sssp,
    recommended_cutoffs,
)
from pwgui.core.qe.options import CalcOptions, build_pw, cutoffs
from pwgui.core.qe.pseudos import PseudoLibrary, file_md5
from pwgui.core.qe.pw_setup import select_pseudos
from pwgui.core.structure.model import Structure

PSEUDOS = Path(__file__).parents[2] / "data" / "pseudos"
DATA = Path(families.__file__).parent / "family_data" / "sssp-1.3.0"
DOJO = "dojo-0.4-pbe-standard"


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([PSEUDOS])
    library.refresh()
    return library


def md5(name: str) -> str:
    return file_md5(PSEUDOS / name)


def write_cached_family(entries: dict[str, FamilyEntry], key: str = DOJO) -> None:
    """A downloaded family as fetch_family_metadata stores it."""
    spec = family_spec(key)
    path = families.family_cache_dir() / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "format": families.FAMILY_CACHE_FORMAT,
                "key": key,
                "source": spec.source,
                "sha256": spec.sha256,
                "entries": {el: dataclasses.asdict(e) for el, e in entries.items()},
            }
        )
    )


def oncv_family() -> dict[str, FamilyEntry]:
    """Si: the ONCV file (which the library would not choose by itself); Fe: another file."""
    return {
        "Si": FamilyEntry("Si", "Si_ONCV_PBE-1.2.upf", md5("Si_ONCV_PBE-1.2.upf"), 36.0, 144.0),
        "Fe": FamilyEntry("Fe", "Fe.pbe-spn-rrkjus_psl.1.0.0.UPF", "0" * 32, 90.0, 1080.0),
        "O": FamilyEntry("O", "O.upf", "1" * 32, 80.0, 320.0),
    }


# ---------------------------------------------------------------- shipped SSSP
def test_shipped_sssp_metadata_matches_its_source_record() -> None:
    source = (DATA / "SOURCE.txt").read_text()
    assert "CC BY 4.0" in source
    listed = dict(re.findall(r"^(SSSP_\S+\.json)\s+md5=([0-9a-f]{32})", source, re.M))
    assert len(listed) == 4
    for name, digest in listed.items():
        assert hashlib.md5((DATA / name).read_bytes()).hexdigest() == digest  # unmodified


@pytest.mark.parametrize("spec", [s for s in FAMILIES if s.kind == "sssp"], ids=lambda s: s.key)
def test_sssp_families_load(spec) -> None:
    family = load_family(spec.key)
    assert len(family.entries) == 103
    for entry in family.entries.values():
        assert re.fullmatch(r"[0-9a-f]{32}", entry.md5)
        assert entry.ecutwfc_ry > 0
        assert entry.ecutrho_ry >= 4 * entry.ecutwfc_ry - 1e-9
    assert family_available(spec.key)


def test_sssp_values() -> None:
    si = load_family("sssp-1.3-pbe-efficiency").entries["Si"]
    assert (si.filename, si.ecutwfc_ry, si.ecutrho_ry) == ("Si.pbe-n-rrkjus_psl.1.0.0.UPF", 30, 240)
    assert family_spec("SSSP Efficiency 1.3.0 (PBE)").key == "sssp-1.3-pbe-efficiency"
    with pytest.raises(FamilyError, match="Unknown pseudopotential family"):
        family_spec("gbrv")
    with pytest.raises(FamilyError, match="Malformed SSSP"):
        parse_sssp({"Si": {"filename": "x"}})


# ---------------------------------------------------------------- PseudoDojo download
def djrepo_archive(repos: dict[str, dict]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, repo in repos.items():
            data = json.dumps(repo).encode()
            info = tarfile.TarInfo(f"{name}.djrepo")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        readme = tarfile.TarInfo("README")
        readme.size = 2
        archive.addfile(readme, io.BytesIO(b"hi"))
    return buffer.getvalue()


SYNTHETIC_REPOS = {
    "Si": {"symbol": "Si", "md5_upf": "A" * 32, "hints": {"normal": {"ecut": 18.0}}},
    "Fe-sp": {"symbol": "Fe", "md5_upf": "b" * 32, "ppgen_hints": {"normal": {"ecut": 45.0}}},
}


def test_parse_djrepo_archive() -> None:
    entries = parse_djrepo_archive(djrepo_archive(SYNTHETIC_REPOS))
    assert entries["Si"] == FamilyEntry("Si", "Si.upf", "a" * 32, 36.0, 144.0)  # Ha → Ry
    assert entries["Fe"].ecutwfc_ry == 90.0  # ppgen hints when there are no hints
    with pytest.raises(FamilyError, match="no djrepo"):
        parse_djrepo_archive(djrepo_archive({}))
    with pytest.raises(FamilyError, match="Malformed"):
        parse_djrepo_archive(b"not a tarball")


def test_fetch_checks_the_pinned_sha256(monkeypatch) -> None:
    data = djrepo_archive(SYNTHETIC_REPOS)
    assert not family_available(DOJO)
    with pytest.raises(FamilyError, match=r"not been downloaded.*--fetch dojo-0\.4-pbe-standard"):
        load_family(DOJO)
    with pytest.raises(FamilyError, match="changed upstream"):
        fetch_family_metadata(DOJO, download=lambda url: data)
    assert not family_available(DOJO)  # nothing stored
    pinned = dataclasses.replace(family_spec(DOJO), sha256=hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(
        families, "FAMILIES", tuple(pinned if s.key == DOJO else s for s in FAMILIES)
    )
    urls = []
    family = fetch_family_metadata(DOJO, download=lambda url: urls.append(url) or data)
    assert urls == ["https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_djrepo.tgz"]
    assert family.entries["Si"].ecutwfc_ry == 36.0
    assert family_available(DOJO)
    assert load_family(DOJO).entries == family.entries

    def offline(url):
        raise OSError("no network")

    with pytest.raises(FamilyError, match="Could not download"):
        fetch_family_metadata(DOJO, download=offline)
    assert fetch_family_metadata("sssp-1.3-pbe-precision", download=offline).entries  # shipped


def test_stale_cache_is_refused() -> None:
    write_cached_family(oncv_family())
    path = families.family_cache_dir() / f"{DOJO}.json"
    data = json.loads(path.read_text())
    data["sha256"] = "0" * 64  # from another pinned archive
    path.write_text(json.dumps(data))
    with pytest.raises(FamilyError, match="Download it again"):
        load_family(DOJO)


# ---------------------------------------------------------------- library
def test_coverage_by_md5(lib) -> None:
    write_cached_family(oncv_family())
    family = load_family(DOJO)
    cov = coverage(lib, family)
    assert set(cov.present) == {"Si"}
    assert cov.present["Si"].filename == "Si_ONCV_PBE-1.2.upf"
    assert cov.present["Si"].md5 == md5("Si_ONCV_PBE-1.2.upf")
    assert set(cov.modified) == {"Fe"}  # the family's file name, but another md5
    assert cov.summary() == "PseudoDojo NC SR 0.4 standard (PBE): 1/3 elements present"
    assert cov.summary(["Si", "Fe"]).endswith("1/2 elements present")
    listed = {c.family.spec.key: c for c in lib.families()}
    assert DOJO in listed
    assert "dojo-0.4-pbe-stringent" not in listed  # not downloaded
    assert listed["sssp-1.3-pbe-efficiency"].present == {}  # synthetic files are not SSSP's


def test_select_prefers_the_family_file(lib) -> None:
    write_cached_family(oncv_family())
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431))
    (plain,) = select_pseudos(s, lib)
    assert plain.info.filename == "Si.pbe-n-kjpaw_psl.1.0.0.UPF"  # PAW first by default
    (chosen,) = select_pseudos(s, lib, family=load_family(DOJO))
    assert chosen.info.filename == "Si_ONCV_PBE-1.2.upf"
    assert not chosen.explicit
    fe = Structure.from_ase(bulk("Fe", "bcc", a=2.87))
    (fallback,) = select_pseudos(fe, lib, family=load_family(DOJO))  # Fe: modified copy only
    assert fallback.info.filename == lib.choose("Fe").filename


def test_family_cutoffs_replace_upf_suggestions(lib) -> None:
    oncv = lib.get("Si_ONCV_PBE-1.2.upf")
    paw = lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")
    assert cutoffs({"Si": oncv}, CalcOptions())[:2] == (60.0, 240.0)  # ONCV: no usable hint
    write_cached_family(oncv_family())
    # a family's tested cutoffs apply to its file whether or not the family is selected
    assert cutoffs({"Si": oncv}, CalcOptions())[:2] == (36.0, 144.0)
    assert cutoffs({"Si": oncv}, CalcOptions(pseudo_family=DOJO))[:2] == (36.0, 144.0)
    assert cutoffs({"Si": oncv}, CalcOptions(pseudo_family=DOJO, precision="high"))[:2] == (
        44.0,
        176.0,
    )
    # a file outside the family keeps its own suggestion
    assert cutoffs({"Si": paw}, CalcOptions(pseudo_family=DOJO)) == cutoffs(
        {"Si": paw}, CalcOptions()
    )
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431))
    text = build_pw(s, {"Si": oncv}, CalcOptions(pseudo_family=DOJO)).to_text(force=True)
    assert "ecutwfc = 36" in text


def test_family_issues(lib) -> None:
    write_cached_family(oncv_family())
    family = load_family(DOJO)
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431))
    good = build_pw(s, {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, CalcOptions(pseudo_family=DOJO))
    assert family_issues(good, family) == []
    other = build_pw(s, {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}, CalcOptions())
    (mixed,) = family_issues(other, family)
    assert (mixed.code, mixed.level) == ("pseudo.family_mixed", "info")
    assert "Si (Si.pbe-n-kjpaw_psl.1.0.0.UPF)" in mixed.message
    fe = Structure.from_ase(bulk("Fe", "bcc", a=2.87))
    modified = build_pw(fe, {"Fe": lib.get("Fe.pbe-spn-rrkjus_psl.1.0.0.UPF")}, CalcOptions())
    (issue,) = family_issues(modified, family)
    assert (issue.code, issue.level, issue.where) == ("pseudo.family_md5", "error", "kind:Fe")


def test_same_name_other_functional_is_not_a_modified_copy(lib) -> None:
    """SSSP's PBEsol files keep the PBE names: a PBE file named like the PBEsol family's is
    the PBE version, not a modified copy."""
    fe_name = "Fe.pbe-spn-rrkjus_psl.1.0.0.UPF"
    write_cached_family(
        {"Fe": FamilyEntry("Fe", fe_name, "0" * 32, 90.0, 1080.0)}, "dojo-0.4-pbesol-standard"
    )
    family = load_family("dojo-0.4-pbesol-standard")
    assert coverage(lib, family).modified == {}
    fe = Structure.from_ase(bulk("Fe", "bcc", a=2.87))
    calc = build_pw(fe, {"Fe": lib.get(fe_name)}, CalcOptions())
    assert [i.code for i in family_issues(calc, family)] == ["pseudo.family_mixed"]


def test_family_by_md5_needs_the_same_element() -> None:
    spec = family_spec(DOJO)
    family = PseudoFamily(spec, {"Si": FamilyEntry("Si", "Si.upf", "c" * 32, 30.0, 120.0)})
    assert family.by_md5["c" * 32].element == "Si"


def test_cutoff_checks_accept_a_family_recommendation(lib) -> None:
    """ONCV files suggest no cutoffs; a family that tested the file supplies them, and the
    check measures against them instead of warning about unknown cutoffs."""
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431))
    oncv = lib.get("Si_ONCV_PBE-1.2.upf")
    codes = lambda calc: {i.code for i in calc.validate()}  # noqa: E731
    assert "pseudo.cutoff_unknown" in codes(build_pw(s, {"Si": oncv}, CalcOptions()))
    write_cached_family(oncv_family())
    assert recommended_cutoffs(oncv)[1].ecutwfc_ry == 36.0
    at = build_pw(s, {"Si": oncv}, CalcOptions(pseudo_family=DOJO))
    assert not codes(at) & {"pseudo.cutoff_unknown", "cutoff.below_suggestion"}
    below = build_pw(s, {"Si": oncv}, CalcOptions(ecutwfc_ry=30.0))
    (issue,) = [i for i in below.validate() if i.code == "cutoff.below_suggestion"]
    assert issue.message.startswith("PseudoDojo NC SR 0.4 standard (PBE) recommends for Si_ONCV")
    assert recommended_cutoffs(lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")) is None


def test_preferred_family_wins_for_a_shared_file(lib) -> None:
    """Two families list the same file with different cutoffs: the selected one wins, else
    the lower recommendation does."""
    oncv = lib.get("Si_ONCV_PBE-1.2.upf")
    entry = oncv_family()["Si"]
    write_cached_family({"Si": entry})
    stringent = "dojo-0.4-pbe-stringent"
    write_cached_family(
        {"Si": dataclasses.replace(entry, ecutwfc_ry=46.0, ecutrho_ry=184.0)}, stringent
    )
    assert recommended_cutoffs(oncv)[0].key == DOJO
    assert recommended_cutoffs(oncv, stringent)[0].key == stringent
    assert cutoffs({"Si": oncv}, CalcOptions())[:2] == (36.0, 144.0)
    assert cutoffs({"Si": oncv}, CalcOptions(pseudo_family=stringent))[:2] == (46.0, 184.0)
    with pytest.raises(FamilyError, match="not been downloaded"):
        cutoffs({"Si": oncv}, CalcOptions(pseudo_family="dojo-0.4-pbesol-standard"))


def test_default_family(lib) -> None:
    assert default_family(lib, ["Si"]) is None  # the synthetic files are in no shipped family
    write_cached_family(oncv_family())
    assert default_family(lib, ["Si"]).spec.key == DOJO
    assert default_family(lib, ["Si", "Fe"]) is None  # Fe's family file is missing
    assert default_family(lib, ["Si"], functional="PBEsol") is None
    assert default_family(lib, []) is None
