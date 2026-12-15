# SPDX-License-Identifier: GPL-3.0-or-later
"""Pseudopotential families: SSSP (Efficiency, Precision) and PseudoDojo (standard, stringent).

A family is a list of one recommended file per element, identified by md5, with recommended
cutoffs. PWGui never ships pseudopotential files, only family metadata:

- **SSSP 1.3.0** metadata is vendored unmodified in ``family_data/sssp-1.3.0`` (CC BY 4.0, see
  its SOURCE.txt; refresh with ``tools/fetch_families.py``).
- **PseudoDojo 0.4** metadata (the ``djrepo`` validation files) carries no explicit licence, so it
  is downloaded on request (:func:`fetch_family_metadata`, ``pwgui pseudo families --fetch``)
  into the cache, checked against a pinned sha256, and stored there in normalized form.

Library files belong to a family when their md5 matches; a file with the family's name but
another md5 is a *modified* copy. Cutoffs are in Ry: SSSP gives ``cutoff_wfc``/``cutoff_rho``;
PseudoDojo gives hints in Ha, of which the ``normal`` one is used, with ecutrho = 4·ecutwfc
(the files are norm-conserving).
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import cache, cached_property, lru_cache
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pwgui.core.qe.validate import Issue
from pwgui.errors import PwguiError

if TYPE_CHECKING:
    from pwgui.core.qe.pseudos import PseudoInfo, PseudoLibrary
    from pwgui.core.qe.pw_input import PwCalculation

FamilyKind = Literal["sssp", "pseudodojo"]
#: version of the normalized metadata written to the cache
FAMILY_CACHE_FORMAT = 1
HA_RY = 2.0  # cutoff hints: Hartree → Rydberg
DOJO_DUAL = 4.0  # ecutrho/ecutwfc for norm-conserving files
_SSSP_VERSION = "1.3.0"
_DOJO_URL = "https://www.pseudo-dojo.org/pseudos/{name}_djrepo.tgz"
_DOJO_ARCHIVE = "https://www.pseudo-dojo.org/pseudos/{name}_upf.tgz"
_SSSP_ARCHIVE = (
    "https://archive.materialscloud.org/api/records/rcyfm-68h65/files/"
    "SSSP_1.3.0_{functional}_{protocol}.tar.gz/content"
)


class FamilyError(PwguiError):
    """Unknown family, or metadata that is missing, corrupt or fails its checksum."""


@dataclass(frozen=True)
class FamilySpec:
    """A family PWGui knows, whether or not its metadata is available yet."""

    key: str  # e.g. "sssp-1.3-pbe-efficiency"
    name: str  # e.g. "SSSP Efficiency 1.3.0"
    functional: str  # PBE or PBEsol (pseudopotential functional, as PseudoInfo.functional)
    kind: FamilyKind
    source: str  # vendored file name, or download URL
    sha256: str = ""  # pinned checksum of the download
    citation: str = ""
    #: the family's pseudopotential files (one archive), downloaded only on request
    archive_url: str = ""
    archive_sha256: str = ""
    archive_size: int = 0  # bytes, for progress when the server sends no length

    @property
    def label(self) -> str:
        return f"{self.name} ({self.functional})"

    @property
    def downloaded(self) -> bool:
        """True when the metadata comes from a download (not shipped with PWGui)."""
        return self.kind == "pseudodojo"


_SSSP_CITATION = (
    "G. Prandini et al., npj Comput. Mater. 4, 72 (2018); Materials Cloud Archive "
    "doi:10.24435/materialscloud:f3-ym"
)
_DOJO_CITATION = "M. J. van Setten et al., Comput. Phys. Commun. 226, 39 (2018)"
#: sha256 of the PseudoDojo v0.4 djrepo archives (www.pseudo-dojo.org, fetched 2026-12-15)
_DOJO_SHA256 = {
    "nc-sr-04_pbe_standard": "092b7bf9cdac2214779686043c17f8bb67686f0fa51fab1526f3469fbef34664",
    "nc-sr-04_pbe_stringent": "176481658aafc78ea0f64e83b6f0d7b2ad95eacded50dc81882556ed851324ab",
    "nc-sr-04_pbesol_standard": "a275c5ef6e1d32852cd9f1d4bc746708763e18cbd2a1aa3d1ed9b0b5e62e9b1c",
    "nc-sr-04_pbesol_stringent": "5cccb204215410eb407d44be468f4d48afc4d4e241c5be3606b34fdd46f0b42f",
}

#: sha256 and size of the families' pseudopotential archives (fetched 2026-12-15; every file's
#: md5 matches the family's metadata)
_ARCHIVES = {
    "sssp-PBE-efficiency": (
        "7a85b71fa3d68df1b5ed33c55c7057681fbf10377ae3b3eac9392924d9189f12",
        59513522,
    ),
    "sssp-PBE-precision": (
        "d91db6b4b3788501d535a5b84ebabf3859ea3e3ac6ea154c4be3718da50f0c85",
        62963841,
    ),
    "sssp-PBEsol-efficiency": (
        "ab590adcac7a56f3710d8040637af63b8b17b70dff2fae3c4725744fbb2034c2",
        60464715,
    ),
    "sssp-PBEsol-precision": (
        "01f0644d859b9f83a075a3a67a56fbd5db0a1768281b8e26a369458ac2a624c6",
        63907272,
    ),
    "nc-sr-04_pbe_standard": (
        "603d7f07d364b60b321aa5c8eb0ae809aab339c3e884e4b62f31c35370991067",
        5230385,
    ),
    "nc-sr-04_pbe_stringent": (
        "7291a544e4a10f77b8f5a8e3984876dfedc24c54ec2eac05d81120510848639e",
        5448379,
    ),
    "nc-sr-04_pbesol_standard": (
        "6e6af9f7ba82d95f8381760780c056b07bdedf7d4c33c1857c97613399ae3c55",
        5201271,
    ),
    "nc-sr-04_pbesol_stringent": (
        "7c89c52051dc3e977589c249f4f1c845fd8e2772f5891670eef127df20195c5d",
        5420063,
    ),
}


def _specs() -> tuple[FamilySpec, ...]:
    specs: list[FamilySpec] = []
    for functional in ("PBE", "PBEsol"):
        for protocol in ("efficiency", "precision"):
            specs.append(
                FamilySpec(
                    key=f"sssp-1.3-{functional.lower()}-{protocol}",
                    name=f"SSSP {protocol.capitalize()} {_SSSP_VERSION}",
                    functional=functional,
                    kind="sssp",
                    source=f"SSSP_{_SSSP_VERSION}_{functional}_{protocol}.json",
                    citation=_SSSP_CITATION,
                    archive_url=_SSSP_ARCHIVE.format(functional=functional, protocol=protocol),
                    archive_sha256=_ARCHIVES[f"sssp-{functional}-{protocol}"][0],
                    archive_size=_ARCHIVES[f"sssp-{functional}-{protocol}"][1],
                )
            )
    for functional in ("PBE", "PBEsol"):
        for accuracy in ("standard", "stringent"):
            name = f"nc-sr-04_{functional.lower()}_{accuracy}"
            specs.append(
                FamilySpec(
                    key=f"dojo-0.4-{functional.lower()}-{accuracy}",
                    name=f"PseudoDojo NC SR 0.4 {accuracy}",
                    functional=functional,
                    kind="pseudodojo",
                    source=_DOJO_URL.format(name=name),
                    sha256=_DOJO_SHA256[name],
                    citation=_DOJO_CITATION,
                    archive_url=_DOJO_ARCHIVE.format(name=name),
                    archive_sha256=_ARCHIVES[name][0],
                    archive_size=_ARCHIVES[name][1],
                )
            )
    return tuple(specs)


#: every family PWGui knows, in menu order
FAMILIES: tuple[FamilySpec, ...] = _specs()


def family_spec(key: str) -> FamilySpec:
    """The family named by its key (``sssp-1.3-pbe-efficiency``) or label, case-insensitive."""
    wanted = key.strip().lower()
    for spec in FAMILIES:
        if wanted in (spec.key, spec.label.lower()):
            return spec
    keys = ", ".join(s.key for s in FAMILIES)
    raise FamilyError(f"Unknown pseudopotential family {key!r}; known: {keys}.")


@dataclass(frozen=True)
class FamilyEntry:
    """The family's file for one element, with its recommended cutoffs (Ry)."""

    element: str
    filename: str
    md5: str
    ecutwfc_ry: float
    ecutrho_ry: float


@dataclass(frozen=True)
class PseudoFamily:
    spec: FamilySpec
    entries: Mapping[str, FamilyEntry]  # by element

    @cached_property
    def by_md5(self) -> dict[str, FamilyEntry]:
        return {e.md5: e for e in self.entries.values()}

    def with_cutoffs(self, info: PseudoInfo, md5: str | None) -> PseudoInfo:
        """``info`` with the family's recommended cutoffs when the file is the family's (by
        md5); unchanged otherwise."""
        import dataclasses

        entry = self.by_md5.get(md5 or "")
        if entry is None or entry.element != info.element:
            return info
        return dataclasses.replace(
            info, wfc_cutoff_ry=entry.ecutwfc_ry, rho_cutoff_ry=entry.ecutrho_ry
        )


# ------------------------------------------------------------------ metadata
def parse_sssp(data: Mapping[str, Any]) -> dict[str, FamilyEntry]:
    """Entries of an SSSP metadata JSON (``{element: {filename, md5, cutoff_wfc, cutoff_rho}}``)."""
    try:
        return {
            element: FamilyEntry(
                element,
                str(v["filename"]),
                str(v["md5"]).lower(),
                float(v["cutoff_wfc"]),
                float(v["cutoff_rho"]),
            )
            for element, v in data.items()
        }
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise FamilyError(f"Malformed SSSP metadata ({exc}).") from None


def parse_djrepo_archive(data: bytes) -> dict[str, FamilyEntry]:
    """Entries of a PseudoDojo ``*_djrepo.tgz``: per element its UPF file (named ``<El>.upf``
    in the table's UPF archive), ``md5_upf`` and the ``normal`` cutoff hint (Ha)."""
    entries: dict[str, FamilyEntry] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in archive.getmembers():
                if not member.isfile() or not member.name.endswith(".djrepo"):
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                repo = json.loads(handle.read())
                element = str(repo["symbol"])
                hints = repo.get("hints") or repo["ppgen_hints"]
                wfc = HA_RY * float(hints["normal"]["ecut"])
                entries[element] = FamilyEntry(
                    element, f"{element}.upf", str(repo["md5_upf"]).lower(), wfc, DOJO_DUAL * wfc
                )
    except (tarfile.TarError, OSError, KeyError, TypeError, ValueError) as exc:
        raise FamilyError(f"Malformed PseudoDojo metadata archive ({exc}).") from None
    if not entries:
        raise FamilyError("The PseudoDojo metadata archive holds no djrepo files.")
    return entries


def family_cache_dir() -> Path:
    from pwgui.config import default_cache_dir

    return default_cache_dir() / "families"


@cache
def _vendored(source: str) -> dict[str, FamilyEntry]:
    path = resources.files("pwgui.core.qe").joinpath("family_data", f"sssp-{_SSSP_VERSION}", source)
    return parse_sssp(json.loads(path.read_text(encoding="utf-8")))


def _cache_file(spec: FamilySpec, cache_dir: Path | None) -> Path:
    return (cache_dir or family_cache_dir()) / f"{spec.key}.json"


def family_available(key: str, cache_dir: Path | None = None) -> bool:
    spec = family_spec(key)
    return not spec.downloaded or _cache_file(spec, cache_dir).is_file()


def load_family(key: str, cache_dir: Path | None = None) -> PseudoFamily:
    """The family's metadata: shipped (SSSP) or from the cache (PseudoDojo, after
    :func:`fetch_family_metadata`)."""
    spec = family_spec(key)
    if not spec.downloaded:
        return PseudoFamily(spec, _vendored(spec.source))
    path = _cache_file(spec, cache_dir)
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        stamp = None
    if stamp is None:
        raise FamilyError(
            f"The {spec.label} metadata has not been downloaded yet. Download it in "
            "Tools → Pseudopotential Library → Families, or run "
            f"`pwgui pseudo families --fetch {spec.key}`."
        )
    return PseudoFamily(spec, _downloaded(str(path), stamp, spec.key))


@lru_cache(maxsize=32)
def _downloaded(path_text: str, stamp: int, key: str) -> Mapping[str, FamilyEntry]:
    """Entries of a cached download (memoized per file version)."""
    spec = family_spec(key)
    path = Path(path_text)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("format") != FAMILY_CACHE_FORMAT or data.get("sha256") != spec.sha256:
            raise ValueError("written by another PWGui version")
        entries = {
            el: FamilyEntry(el, e["filename"], e["md5"], e["ecutwfc_ry"], e["ecutrho_ry"])
            for el, e in data["entries"].items()
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise FamilyError(
            f"{path}: unusable {spec.label} metadata ({exc}). Download it again."
        ) from None
    return entries


@lru_cache(maxsize=1024)
def _md5(path_text: str, size: int, stamp: int) -> str:
    from pwgui.core.qe.pseudos import file_md5

    return file_md5(Path(path_text))


def info_md5(info: PseudoInfo) -> str | None:
    """md5 of a pseudopotential file (memoized per path, size and mtime); None if unreadable."""
    if info.md5:
        return info.md5
    try:
        st = info.path.stat()
    except OSError:
        return None
    return _md5(str(info.path), st.st_size, st.st_mtime_ns)


def recommended_cutoffs(
    info: PseudoInfo, prefer: str | None = None, cache_dir: Path | None = None
) -> tuple[FamilySpec, FamilyEntry] | None:
    """The cutoffs a family tested this file with (md5 match in an available family), or
    None. The ``prefer``red family wins when it lists the file; otherwise the lowest
    recommendation does. Defaults (:func:`~pwgui.core.qe.options.cutoffs`) and validation
    both use them in place of the UPF header's hints."""
    md5 = info_md5(info)
    if md5 is None:
        return None
    best: tuple[FamilySpec, FamilyEntry] | None = None
    for spec in FAMILIES:
        if not family_available(spec.key, cache_dir):
            continue
        try:
            entry = load_family(spec.key, cache_dir).by_md5.get(md5)
        except FamilyError:
            continue  # unusable metadata: the families list reports it
        if entry is None or entry.element != info.element:
            continue
        if spec.key == prefer:
            return spec, entry
        if best is None or entry.ecutwfc_ry < best[1].ecutwfc_ry:
            best = (spec, entry)
    return best


def with_recommended_cutoffs(info: PseudoInfo, prefer: str | None = None) -> PseudoInfo:
    """``info`` with a family's tested cutoffs (:func:`recommended_cutoffs`) in place of its
    header's hints; unchanged when no family lists the file."""
    import dataclasses

    found = recommended_cutoffs(info, prefer)
    if found is None:
        return info
    return dataclasses.replace(
        info, wfc_cutoff_ry=found[1].ecutwfc_ry, rho_cutoff_ry=found[1].ecutrho_ry
    )


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "pwgui"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data: bytes = response.read()
    return data


def fetch_family_metadata(
    key: str,
    cache_dir: Path | None = None,
    download: Callable[[str], bytes] | None = None,
) -> PseudoFamily:
    """Download a family's metadata, check its pinned sha256 and store it in the cache (only
    the metadata: filenames, md5s, cutoffs). Shipped families need no download."""
    spec = family_spec(key)
    if not spec.downloaded:
        return load_family(key, cache_dir)
    try:
        data = (download or _download)(spec.source)
    except OSError as exc:
        raise FamilyError(
            f"Could not download {spec.source}: {exc}. Check the connection."
        ) from exc
    digest = hashlib.sha256(data).hexdigest()
    if digest != spec.sha256:
        raise FamilyError(
            f"{spec.source} has sha256 {digest}, not the {spec.sha256} this PWGui expects: "
            "the file changed upstream. Nothing was stored; an update of PWGui pins the new one."
        )
    entries = parse_djrepo_archive(data)
    path = _cache_file(spec, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "format": FAMILY_CACHE_FORMAT,
        "key": spec.key,
        "source": spec.source,
        "sha256": spec.sha256,
        "entries": {
            el: {
                "filename": e.filename,
                "md5": e.md5,
                "ecutwfc_ry": e.ecutwfc_ry,
                "ecutrho_ry": e.ecutrho_ry,
            }
            for el, e in sorted(entries.items())
        },
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return PseudoFamily(spec, entries)


# ------------------------------------------------------------------ library coverage
@dataclass(frozen=True)
class FamilyCoverage:
    """Which of a family's files the library holds (matched by md5)."""

    family: PseudoFamily
    present: Mapping[str, PseudoInfo] = field(default_factory=dict)  # element → library file
    modified: Mapping[str, PseudoInfo] = field(default_factory=dict)  # same name, other md5

    def summary(self, elements: Iterable[str] | None = None) -> str:
        """ "SSSP Efficiency 1.3.0 (PBE): 15/103 elements present" (of ``elements`` if given)."""
        wanted = list(self.family.entries) if elements is None else list(dict.fromkeys(elements))
        have = sum(1 for el in wanted if el in self.present)
        return f"{self.family.spec.label}: {have}/{len(wanted)} elements present"


def family_file(library: PseudoLibrary, family: PseudoFamily, element: str) -> PseudoInfo | None:
    """The library's copy of the family's file for ``element`` (md5 match), with md5 set."""
    import dataclasses

    entry = family.entries.get(element)
    if entry is None:
        return None
    for info in library.for_element(element):
        md5 = library.md5(info)
        if md5 == entry.md5:
            return dataclasses.replace(info, md5=md5)
    return None


def coverage(
    library: PseudoLibrary, family: PseudoFamily, elements: Iterable[str] | None = None
) -> FamilyCoverage:
    """Match the library against the family, for ``elements`` (default: all the library has).
    Only files of the family's elements are hashed; the md5s are cached with the index."""
    import dataclasses

    wanted = library.elements() if elements is None else list(dict.fromkeys(elements))
    present: dict[str, PseudoInfo] = {}
    modified: dict[str, PseudoInfo] = {}
    for element in wanted:
        entry = family.entries.get(element)
        if entry is None:
            continue
        for info in library.for_element(element):
            md5 = library.md5(info)
            if md5 == entry.md5:
                present.setdefault(element, dataclasses.replace(info, md5=md5))
            elif _same_name_and_functional(info, entry, family):
                modified.setdefault(element, dataclasses.replace(info, md5=md5))
    for element in present:
        modified.pop(element, None)
    return FamilyCoverage(family, present, modified)


def _same_name_and_functional(info: PseudoInfo, entry: FamilyEntry, family: PseudoFamily) -> bool:
    """A file named like the family's, for the family's functional: a modified copy when its
    md5 differs. (SSSP's PBEsol files keep the PBE file names, so a PBE file named like a
    PBEsol family's file is the other functional's version, not a modified copy.)"""
    if info.filename.lower() != entry.filename.lower():
        return False
    return info.functional is None or info.functional.lower() == family.spec.functional.lower()


def default_family(
    library: PseudoLibrary,
    elements: Iterable[str],
    functional: str = "PBE",
    prefer_nc: bool = False,
    cache_dir: Path | None = None,
) -> PseudoFamily | None:
    """The family to follow by default: the first available family of ``functional`` whose
    files the library holds for every element (by md5), or None. SSSP Efficiency comes first;
    with ``prefer_nc`` (hybrids) the norm-conserving PseudoDojo tables do."""
    wanted = list(dict.fromkeys(elements))
    if not wanted:
        return None
    order = sorted(FAMILIES, key=lambda s: (s.kind != "pseudodojo") if prefer_nc else 0)
    for spec in order:
        if spec.functional.lower() != functional.lower() or not family_available(
            spec.key, cache_dir
        ):
            continue
        try:
            family = load_family(spec.key, cache_dir)
        except FamilyError:
            continue
        if all(family_file(library, family, el) is not None for el in wanted):
            return family
    return None


# ------------------------------------------------------------------ validation
def family_issues(calc: PwCalculation, family: PseudoFamily) -> list[Issue]:
    """Checks for a calculation set up with ``family``: elements whose file is not the
    family's (``pseudo.family_mixed``, info) and files named like the family's but with
    another md5 (``pseudo.family_md5``, error: a modified or regenerated file)."""
    issues: list[Issue] = []
    outside: list[str] = []
    by_md5 = family.by_md5
    label = family.spec.label
    for kind, info in calc.pseudos.items():
        entry = family.entries.get(info.element)
        md5 = info_md5(info)
        if md5 is not None and md5 in by_md5 and by_md5[md5].element == info.element:
            continue
        if entry is not None and _same_name_and_functional(info, entry, family):
            issues.append(
                Issue(
                    "error",
                    "pseudo.family_md5",
                    f"{info.filename} has the name of the {label} file for {info.element}, but "
                    f"not its content (md5 {md5 or 'unknown'}, expected {entry.md5}): it was "
                    "modified or regenerated. Use the original file from the family.",
                    f"kind:{kind}",
                )
            )
            continue
        outside.append(f"{kind} ({info.filename})")
    if outside:
        issues.append(
            Issue(
                "info",
                "pseudo.family_mixed",
                f"Not from {label}: {', '.join(outside)}. Their cutoffs come from the files' own "
                "suggestions, and the family's tested accuracy does not cover them.",
                "pseudos",
            )
        )
    return issues


__all__ = [
    "FAMILIES",
    "FamilyCoverage",
    "FamilyEntry",
    "FamilyError",
    "FamilySpec",
    "PseudoFamily",
    "coverage",
    "default_family",
    "family_available",
    "family_cache_dir",
    "family_file",
    "family_issues",
    "family_spec",
    "fetch_family_metadata",
    "info_md5",
    "load_family",
    "parse_djrepo_archive",
    "parse_sssp",
    "recommended_cutoffs",
    "with_recommended_cutoffs",
]
