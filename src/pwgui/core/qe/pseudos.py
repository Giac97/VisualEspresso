# SPDX-License-Identifier: GPL-3.0-or-later
"""Pseudopotential library: fast UPF header reading, indexing, selection and suggested cutoffs.

Only ``PP_HEADER`` is read (streamed); the rest of a UPF file (often megabytes, with ``PP_INFO``
sections that are not valid XML) is never parsed. UPF v2 (attributes) and v1 (positional text)
are supported.

Suggested cutoffs are trusted only when the header has a positive ``wfc_cutoff``: ONCVPSP-generated
files (SG15, PseudoDojo) write a *radius* in bohr into ``rho_cutoff`` and no ``wfc_cutoff``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import html
import json
import logging
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pwgui.errors import PseudoError

if TYPE_CHECKING:
    from pwgui.core.qe.families import FamilyCoverage

log = logging.getLogger(__name__)

PseudoType = Literal["NC", "SL", "US", "PAW"]
Relativistic = Literal["no", "scalar", "full"]
CACHE_FORMAT = 2  # 2: PseudoInfo.n_wfc
_CHUNK = 65536
_MAX_HEADER_SCAN = 8 * 1024 * 1024  # give up if PP_HEADER is not within the first 8 MB

# --------------------------------------------------------------------------- functionals
#: QE short-name combinations (exch, corr, gradient exch, gradient corr) → canonical label
_FUNCTIONAL_PARTS: dict[tuple[str, ...], str] = {
    ("SLA", "PZ", "NOGX", "NOGC"): "LDA",
    ("SLA", "PW", "NOGX", "NOGC"): "LDA",
    ("SLA", "PZ"): "LDA",
    ("SLA", "PW", "PBX", "PBC"): "PBE",
    ("SLA", "PW", "PBE", "PBE"): "PBE",  # old UPF v1 spelling
    ("SLA", "PW", "PSX", "PSC"): "PBEsol",
    ("SLA", "PW", "RPB", "PBC"): "revPBE",
    ("SLA", "PW", "REVX", "PBC"): "revPBE",
    ("SLA", "PW", "GGX", "GGC"): "PW91",
    ("SLA", "LYP", "B88", "BLYP"): "BLYP",
}
#: literal functional names (upper case, without separators) → canonical label
_FUNCTIONAL_NAMES = {
    "LDA": "LDA",
    "PZ": "LDA",
    "PW": "LDA",
    "PBE": "PBE",
    "PBESOL": "PBEsol",
    "REVPBE": "revPBE",
    "PW91": "PW91",
    "BLYP": "BLYP",
    "PBE0": "PBE0",
    "HSE": "HSE",
    "B3LYP": "B3LYP",
    "SCAN": "SCAN",
}


def normalize_functional(raw: str) -> str | None:
    """Canonical label for a UPF functional string (``SLA PW PBX PBC`` → ``PBE``), else None."""
    parts = tuple(p.upper() for p in raw.replace("+", " ").split())
    if not parts:
        return None
    if parts in _FUNCTIONAL_PARTS:
        return _FUNCTIONAL_PARTS[parts]
    if len(parts) >= 4 and parts[:4] in _FUNCTIONAL_PARTS:
        return _FUNCTIONAL_PARTS[parts[:4]]
    name = re.sub(r"[-_\s]", "", raw.upper())
    return _FUNCTIONAL_NAMES.get(name)


# --------------------------------------------------------------------------- header model
@dataclass(frozen=True)
class PseudoInfo:
    """What PWGui knows about one pseudopotential file, from its ``PP_HEADER`` only."""

    path: Path
    element: str
    pseudo_type: PseudoType
    functional_raw: str
    functional: str | None  # normalized label, None if unrecognized
    relativistic: Relativistic | None  # None: not stated (UPF v1)
    has_so: bool
    z_valence: float
    core_correction: bool
    wfc_cutoff_ry: float | None  # suggested; None when missing, zero or unreliable
    rho_cutoff_ry: float | None
    upf_version: str
    library_hint: str | None = None
    md5: str | None = None  # computed lazily (PseudoLibrary.md5)
    #: atomic wavefunctions (PP_CHI) in the file, which projwfc.x projects on; None: not stated
    n_wfc: int | None = None

    @property
    def filename(self) -> str:
        return self.path.name

    @property
    def is_ultrasoft_or_paw(self) -> bool:
        return self.pseudo_type in ("US", "PAW")

    def describe(self) -> str:
        """Short one-line summary, e.g. ``PAW · PBE · 4 e⁻ · 44/175 Ry``."""
        bits = [self.pseudo_type, self.functional or self.functional_raw.strip() or "?"]
        bits.append(f"{self.z_valence:g} e⁻")
        if self.has_so:
            bits.append("spin–orbit")
        if self.wfc_cutoff_ry:
            rho = f"/{self.rho_cutoff_ry:.0f}" if self.rho_cutoff_ry else ""
            bits.append(f"{self.wfc_cutoff_ry:.0f}{rho} Ry")
        return " · ".join(bits)

    def to_json(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["path"] = str(self.path)
        return d

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> PseudoInfo:
        values = dict(d)
        values["path"] = Path(values["path"])
        return cls(**values)


def library_hint(filename: str) -> str | None:
    """Pseudopotential family guessed from the file name (best effort, for display)."""
    name = filename.lower()
    if m := re.search(r"_psl\.(\d+\.\d+\.\d+)", name):
        return f"pslibrary-{m.group(1)}"
    if "dojo" in name:
        return "pseudo-dojo"
    if m := re.search(r"_oncv_[a-z]+-(\d+\.\d+)", name):
        return f"sg15-{m.group(1)}"
    if "gbrv" in name:
        return "gbrv"
    if "sssp" in name:
        return "sssp"
    return None


# --------------------------------------------------------------------------- header reading
_ATTR = re.compile(r'([A-Za-z_][\w:.-]*)\s*=\s*"([^"]*)"')
_TRUE = {"t", "true", ".true.", "1", "yes"}


def _bool(value: str | None) -> bool:
    return (value or "").strip().lower() in _TRUE


def _float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value.strip().replace("d", "e").replace("D", "e"))
    except ValueError:
        return None


def _suggested_cutoffs(wfc: float | None, rho: float | None) -> tuple[float | None, float | None]:
    if not wfc or wfc <= 0:
        return None, None  # 0 = unknown; rho alone is unreliable (ONCVPSP writes a radius)
    if not rho or rho < wfc:
        return wfc, None
    return wfc, rho


def _scan_header(path: Path) -> tuple[str, str]:
    """(file prefix, header text): stream until the end of PP_HEADER."""
    buf = ""
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        while len(buf) < _MAX_HEADER_SCAN:
            chunk = fh.read(_CHUNK)
            if not chunk:
                break
            buf += chunk
            start = buf.find("<PP_HEADER")
            if start < 0:
                continue
            end_v1 = buf.find("</PP_HEADER>", start)
            close = buf.find(">", start)
            if close >= 0 and buf[close - 1] == "/":  # v2: <PP_HEADER .../>
                return buf[:start], buf[start : close + 1]
            if end_v1 >= 0:  # v1 (or v2 with an explicit end tag)
                return buf[:start], buf[start : end_v1 + len("</PP_HEADER>")]
    raise PseudoError(f"{path}: no complete PP_HEADER found; is this a UPF file?")


def read_upf_header(path: str | Path) -> PseudoInfo:
    """Header information of a UPF (v1 or v2) file. Raises PseudoError if it cannot be read."""
    path = Path(path)
    try:
        prefix, header = _scan_header(path)
    except OSError as exc:
        raise PseudoError(f"{path}: cannot read ({exc.strerror or exc}).") from exc
    version_match = re.search(r'<UPF\s+version\s*=\s*"([^"]+)"', prefix)
    attrs = {k.lower(): html.unescape(v) for k, v in _ATTR.findall(header.split(">", 1)[0])}
    try:
        if "element" in attrs:
            return _from_v2(path, attrs, version_match.group(1) if version_match else "2")
        return _from_v1(path, header)
    except (KeyError, ValueError, IndexError) as exc:
        raise PseudoError(f"{path}: malformed PP_HEADER ({exc}).") from exc


def _pseudo_type(raw: str, ultrasoft: bool, paw: bool) -> PseudoType:
    kind = raw.strip().upper()
    if paw or kind == "PAW":
        return "PAW"
    if ultrasoft or kind in ("US", "USPP"):
        return "US"
    if kind == "SL":
        return "SL"
    if kind in ("NC", "1/R", ""):
        return "NC"
    raise ValueError(f"unknown pseudo_type {raw!r}")


def _from_v2(path: Path, a: Mapping[str, str], version: str) -> PseudoInfo:
    functional_raw = a.get("functional", "")
    relativistic = a.get("relativistic", "").strip().lower()
    wfc, rho = _suggested_cutoffs(_float(a.get("wfc_cutoff")), _float(a.get("rho_cutoff")))
    z = _float(a.get("z_valence"))
    if z is None:
        raise ValueError("missing z_valence")
    return PseudoInfo(
        path=path,
        element=a["element"].strip().capitalize(),
        pseudo_type=_pseudo_type(
            a.get("pseudo_type", ""), _bool(a.get("is_ultrasoft")), _bool(a.get("is_paw"))
        ),
        functional_raw=functional_raw.strip(),
        functional=normalize_functional(functional_raw),
        relativistic=relativistic if relativistic in ("no", "scalar", "full") else None,  # type: ignore[arg-type]
        has_so=_bool(a.get("has_so")),
        z_valence=z,
        core_correction=_bool(a.get("core_correction")),
        wfc_cutoff_ry=wfc,
        rho_cutoff_ry=rho,
        upf_version=version,
        library_hint=library_hint(path.name),
        n_wfc=_int(a.get("number_of_wfc")),
    )


def _int(text: str | None) -> int | None:
    try:
        return int(str(text).strip()) if text is not None else None
    except ValueError:
        return None


def _v1_wavefunctions(lines: list[list[str]]) -> int | None:
    """UPF v1: the count before "Number of Wavefunctions, Number of Projectors"."""
    for words in lines:
        if "Wavefunctions," in words and words and words[0].isdigit():
            return int(words[0])
    return None


def _from_v1(path: Path, header: str) -> PseudoInfo:
    body = header.split(">", 1)[1].rsplit("</PP_HEADER>", 1)[0]
    lines = [ln.split() for ln in body.splitlines() if ln.strip()]
    # 0 version, 1 element, 2 type, 3 nlcc, 4 functional (4 words + text), 5 z, 6 etot, 7 cutoffs
    functional_raw = " ".join(lines[4][:4])
    wfc, rho = _suggested_cutoffs(_float(lines[7][0]), _float(lines[7][1]))
    return PseudoInfo(
        path=path,
        element=lines[1][0].strip().capitalize(),
        pseudo_type=_pseudo_type(lines[2][0], False, False),
        functional_raw=functional_raw,
        functional=normalize_functional(functional_raw),
        relativistic=None,
        has_so=False,
        z_valence=float(lines[5][0]),
        core_correction=_bool(lines[3][0]),
        wfc_cutoff_ry=wfc,
        rho_cutoff_ry=rho,
        upf_version="1",
        library_hint=library_hint(path.name),
        n_wfc=_v1_wavefunctions(lines),
    )


def file_md5(path: Path) -> str:
    """md5 of a file (identifies a pseudopotential across machines and file names)."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------- cutoffs
@dataclass(frozen=True)
class CutoffSuggestion:
    """Cutoffs (Ry) for a set of pseudopotentials, with the files that had no suggestion."""

    ecutwfc: float  # Ry
    ecutrho: float  # Ry
    missing: tuple[str, ...]  # files without a usable suggestion (fallback used for them)


#: ecutrho/ecutwfc ratio when only ecutwfc is known
DUAL_NC, DUAL_USPAW = 4.0, 8.0
#: (ecutwfc, ecutrho) in Ry for files without a suggestion: NC needs a higher ecutwfc, US/PAW a
#: higher ecutrho. Conservative, generic values; the GUI and validator flag them as guesses.
FALLBACK_NC = (60.0, 240.0)
FALLBACK_USPAW = (40.0, 320.0)


def suggested_cutoffs(
    pseudos: Iterable[PseudoInfo], fallback: tuple[float, float] | None = None
) -> CutoffSuggestion:
    """Largest suggested cutoffs over the selected pseudopotentials (Ry).

    Each file contributes its suggested rho cutoff, or ``dual × wfc`` when it suggests only a
    wavefunction cutoff (dual 4 for NC, 8 for US/PAW). Files without suggestions contribute a
    fallback (``fallback`` if given, else :data:`FALLBACK_NC` / :data:`FALLBACK_USPAW` by type)
    and are listed in ``missing``. ecutrho is at least 4 × ecutwfc (QE's minimum).
    """
    selected = list(pseudos)
    if not selected:
        wfc, rho = fallback or FALLBACK_USPAW
        return CutoffSuggestion(wfc, max(rho, DUAL_NC * wfc), ())
    wfc, rho = 0.0, 0.0
    missing: list[str] = []
    for p in selected:
        if p.wfc_cutoff_ry is None:
            missing.append(p.filename)
            guess = fallback or (FALLBACK_USPAW if p.is_ultrasoft_or_paw else FALLBACK_NC)
            wfc, rho = max(wfc, guess[0]), max(rho, guess[1])
            continue
        dual = DUAL_USPAW if p.is_ultrasoft_or_paw else DUAL_NC
        wfc = max(wfc, p.wfc_cutoff_ry)
        rho = max(rho, p.rho_cutoff_ry or dual * p.wfc_cutoff_ry)
    return CutoffSuggestion(wfc, max(rho, DUAL_NC * wfc), tuple(missing))


def common_directory(pseudos: Iterable[PseudoInfo]) -> Path | None:
    """The single directory holding all these files (pw.x reads one ``pseudo_dir``), else None."""
    parents = {p.path.parent for p in pseudos}
    return parents.pop() if len(parents) == 1 else None


def default_cache_path() -> Path:
    """Where the pseudopotential index is cached (``<cache dir>/pseudos.json``)."""
    from pwgui.config import default_cache_dir

    return default_cache_dir() / "pseudos.json"


# --------------------------------------------------------------------------- library
@dataclass
class RefreshReport:
    """What :meth:`PseudoLibrary.refresh` found: new, changed, removed and unreadable files."""

    added: list[Path] = field(default_factory=list)
    updated: list[Path] = field(default_factory=list)
    removed: list[Path] = field(default_factory=list)
    unchanged: int = 0
    errors: list[tuple[Path, str]] = field(default_factory=list)

    def summary(self) -> str:
        text = (
            f"{len(self.added)} added, {len(self.updated)} updated, {len(self.removed)} removed, "
            f"{self.unchanged} unchanged"
        )
        return text + (f", {len(self.errors)} unreadable" if self.errors else "")


_TYPE_PREFERENCE = {"PAW": 0, "US": 1, "NC": 2, "SL": 3}


def is_upf(path: Path) -> bool:
    return path.suffix.lower() == ".upf"


class PseudoLibrary:
    """Index of the UPF files in some directories (not recursive), cached by (size, mtime).

    Call :meth:`refresh` to (re)scan; it only re-reads files that changed.
    """

    def __init__(self, dirs: Sequence[Path], cache: Path | None = None) -> None:
        self.dirs = tuple(Path(d).expanduser() for d in dirs)
        self.cache = cache
        self._entries: dict[Path, tuple[int, int, PseudoInfo]] = {}
        self._load_cache()

    # ------------------------------------------------------------------ cache
    def _load_cache(self) -> None:
        if self.cache is None or not self.cache.exists():
            return
        try:
            data = json.loads(self.cache.read_text(encoding="utf-8"))
            if data.get("format") != CACHE_FORMAT:
                return
            for key, entry in data.get("files", {}).items():
                info = PseudoInfo.from_json(entry["info"])
                self._entries[Path(key)] = (int(entry["size"]), int(entry["mtime_ns"]), info)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("Ignoring unreadable pseudopotential cache %s: %s", self.cache, exc)
            self._entries.clear()

    def save_cache(self) -> None:
        if self.cache is None:
            return
        files = {
            str(path): {"size": size, "mtime_ns": mtime, "info": info.to_json()}
            for path, (size, mtime, info) in sorted(self._entries.items())
        }
        try:
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache.with_suffix(".tmp")
            tmp.write_text(json.dumps({"format": CACHE_FORMAT, "files": files}, indent=1), "utf-8")
            os.replace(tmp, self.cache)
        except OSError as exc:
            log.warning("Could not write the pseudopotential cache %s: %s", self.cache, exc)

    # ------------------------------------------------------------------ scanning
    def refresh(self) -> RefreshReport:
        """Rescan the directories; only new or changed files (size, mtime) are parsed again."""
        report = RefreshReport()
        seen: set[Path] = set()
        for directory in self.dirs:
            if not directory.is_dir():
                continue
            for path in sorted(p for p in directory.iterdir() if is_upf(p) and p.is_file()):
                path = path.resolve()
                if path in seen:
                    continue
                seen.add(path)
                stat = path.stat()
                old = self._entries.get(path)
                if old is not None and old[:2] == (stat.st_size, stat.st_mtime_ns):
                    report.unchanged += 1
                    continue
                try:
                    info = read_upf_header(path)
                except PseudoError as exc:
                    report.errors.append((path, str(exc)))
                    self._entries.pop(path, None)
                    continue
                self._entries[path] = (stat.st_size, stat.st_mtime_ns, info)
                (report.updated if old is not None else report.added).append(path)
        for path in [p for p in self._entries if p not in seen]:
            del self._entries[path]
            report.removed.append(path)
        if report.added or report.updated or report.removed:
            self.save_cache()
        return report

    # ------------------------------------------------------------------ queries
    def all(self) -> list[PseudoInfo]:
        """Every indexed file, ordered by element then file name (directory order breaks ties)."""
        order = {d.resolve(): i for i, d in enumerate(self.dirs)}
        infos = [info for _, _, info in self._entries.values()]
        return sorted(
            infos, key=lambda p: (p.element, p.filename.lower(), order.get(p.path.parent, 99))
        )

    def elements(self) -> list[str]:
        return sorted({p.element for p in self.all()})

    def for_element(
        self,
        element: str,
        functional: str | None = None,
        relativistic: Relativistic | None = None,
    ) -> list[PseudoInfo]:
        el = element.strip().capitalize()
        return [
            p
            for p in self.all()
            if p.element == el
            and (functional is None or (p.functional or "").lower() == functional.lower())
            and (relativistic is None or p.relativistic == relativistic)
        ]

    def choose(
        self, element: str, functional: str | None = "PBE", prefer_nc: bool = False
    ) -> PseudoInfo | None:
        """Deterministic default for an element.

        Preference: matching functional, then files with suggested cutoffs, then PAW > US > NC,
        then file name. Spin–orbit (fully relativistic) files are only chosen if nothing else.
        ``prefer_nc`` (hybrid functionals) puts norm-conserving files first, before the cutoff
        criterion: ONCV files usually carry no usable suggestion.
        """
        candidates = self.for_element(element)
        if not candidates:
            return None

        def rank(p: PseudoInfo) -> tuple[int, int, int, int, int, str]:
            func_ok = functional is None or (p.functional or "").lower() == functional.lower()
            return (
                0 if func_ok else 1,
                1 if p.has_so else 0,
                0 if not prefer_nc or p.pseudo_type == "NC" else 1,
                0 if p.wfc_cutoff_ry else 1,
                _TYPE_PREFERENCE.get(p.pseudo_type, 9),
                p.filename.lower(),
            )

        return min(candidates, key=rank)

    def get(self, name_or_md5: str) -> PseudoInfo:
        """By file name (first directory wins) or md5. Raises PseudoError if unknown."""
        for info in self.all():
            if info.filename == name_or_md5:
                return info
        if re.fullmatch(r"[0-9a-f]{32}", name_or_md5):
            for info in self.all():
                if self.md5(info) == name_or_md5:
                    return self._entries[info.path][2]
        raise PseudoError(
            f"Pseudopotential {name_or_md5!r} is not in the library "
            f"({', '.join(str(d) for d in self.dirs) or 'no directories'}). Add its directory "
            "in Preferences or with `pwgui config set pseudos.dirs …`."
        )

    def md5(self, info: PseudoInfo) -> str:
        """md5 of the file, computed once and cached with the index."""
        entry = self._entries.get(info.path)
        if entry is not None and entry[2].md5:
            return entry[2].md5
        digest = file_md5(info.path)
        if entry is not None:
            self._entries[info.path] = (
                entry[0],
                entry[1],
                dataclasses.replace(entry[2], md5=digest),
            )
            self.save_cache()
        return digest

    def families(self, cache_dir: Path | None = None) -> list[FamilyCoverage]:
        """Coverage of every family whose metadata is available (shipped, or downloaded into
        ``cache_dir``), matched by md5."""
        from pwgui.core.qe.families import FAMILIES, coverage, family_available, load_family

        return [
            coverage(self, load_family(spec.key, cache_dir))
            for spec in FAMILIES
            if family_available(spec.key, cache_dir)
        ]

    def __len__(self) -> int:
        return len(self._entries)


__all__ = [
    "FALLBACK_NC",
    "FALLBACK_USPAW",
    "CutoffSuggestion",
    "PseudoInfo",
    "PseudoLibrary",
    "RefreshReport",
    "common_directory",
    "default_cache_path",
    "file_md5",
    "library_hint",
    "normalize_functional",
    "read_upf_header",
    "suggested_cutoffs",
]
