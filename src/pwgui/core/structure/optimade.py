# SPDX-License-Identifier: GPL-3.0-or-later
"""Structure search in public databases through OPTIMADE (https://www.optimade.org).

A small client on ``urllib`` and ``json`` (M3 decision D2). Queries go out only when asked
(D3): nothing here runs at import or start-up. :func:`search` asks one provider for one page;
:func:`search_many` asks several at once, and one failing never blocks the others.
:func:`to_structure` turns an entry into a :class:`Structure`, and refuses entries it cannot
represent (partial occupancies, fewer than three periodic directions) instead of guessing.

Facts about the providers (checked 2026-12-16, recorded answers in ``tests/data/optimade``):
- ``response_fields`` must name only fields the provider knows: Alexandria answers 400 to an
  unknown one, so :data:`RESPONSE_FIELDS` keeps to OPTIMADE 1.1 fields every provider has.
- Filters on optional fields can be refused: Alexandria (400) for ``space_group_it_number``,
  COD (501) for ``structure_features``. Such refusals become that provider's error.
- ``links.next`` is a string (Materials Project, Alexandria) or an object with ``href`` (COD).
  Materials Project's is ``http://`` for an ``https://`` query: next pages are followed only on
  the provider's own host, and never downgraded to ``http``.
- COD names species per site (``Pt1_49_555``): sites become elements, not species labels.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ase.data import atomic_numbers, chemical_symbols

from pwgui.config import Config
from pwgui.core.qe.validate import Issue
from pwgui.core.structure.model import Structure
from pwgui.errors import OptimadeError, PwguiError

TIMEOUT_S = 30.0
DEFAULT_PAGE_LIMIT = 20
MAX_PAGE_LIMIT = 100
#: Closer sites than this (Å) are reported: duplicated atoms in experimental entries.
MIN_DISTANCE = 0.5
#: Entries larger than this skip the distance check (it is quadratic).
DISTANCE_CHECK_MAX_SITES = 2000

#: Fields requested from every provider (all in OPTIMADE 1.1).
RESPONSE_FIELDS = (
    "chemical_formula_reduced",
    "chemical_formula_descriptive",
    "nsites",
    "nelements",
    "lattice_vectors",
    "cartesian_site_positions",
    "species",
    "species_at_sites",
    "structure_features",
    "dimension_types",
    "last_modified",
)

Fetch = Callable[[str, float], bytes]


@dataclass(frozen=True)
class Provider:
    key: str
    name: str
    base_url: str  # without /v1
    description: str = ""
    #: Ticked in a new search (OQMD is listed but often does not answer).
    default: bool = True
    #: The entry's page for people, with ``{id}``; empty: only the OPTIMADE address.
    page_url: str = ""

    @property
    def host(self) -> str:
        return urllib.parse.urlsplit(self.base_url).netloc


PROVIDERS: tuple[Provider, ...] = (
    Provider(
        "mp",
        "Materials Project",
        "https://optimade.materialsproject.org",
        "DFT (PBE, r²SCAN) structures; CC BY 4.0.",
        page_url="https://next-gen.materialsproject.org/materials/{id}",
    ),
    Provider(
        "alexandria",
        "Alexandria (PBE)",
        "https://alexandria.icams.rub.de/pbe",
        "DFT (PBE) structures, many hypothetical; CC BY 4.0.",
    ),
    Provider(
        "cod",
        "COD",
        "https://www.crystallography.net/cod/optimade",
        "Crystallography Open Database: experimental structures, some disordered; CC0.",
        page_url="https://www.crystallography.net/cod/{id}.html",
    ),
    Provider(
        "oqmd",
        "OQMD",
        "https://oqmd.org/optimade",
        "Open Quantum Materials Database: DFT structures. Often slow to answer.",
        default=False,
    ),
)


def providers(config: Config | None = None) -> list[Provider]:
    """The built-in providers, then the user's (``optimade.providers``), named by host."""
    result = list(PROVIDERS)
    known = {p.base_url for p in result}
    for url in config.optimade_providers if config is not None else ():
        url = url.rstrip("/")
        if url.endswith("/v1"):
            url = url[: -len("/v1")]
        if url in known:
            continue
        known.add(url)
        host = urllib.parse.urlsplit(url).netloc or url
        result.append(Provider(f"custom:{host}", host, url, "Added in the configuration."))
    return result


def entry_page(entry: Entry, config: Config | None = None) -> str:
    """Where a browser shows ``entry``: the provider's own page if it has one, else the
    entry's OPTIMADE address (JSON)."""
    for p in providers(config):
        if p.key == entry.provider and p.page_url:
            return p.page_url.format(id=urllib.parse.quote(entry.id, safe=""))
    return entry.url


def provider(key: str, config: Config | None = None) -> Provider:
    for p in providers(config):
        if p.key == key or p.base_url == key.rstrip("/"):
            return p
    names = ", ".join(p.key for p in providers(config))
    raise OptimadeError(f"Unknown database '{key}'. Known: {names}, or a base URL in the config.")


# =========================================================================== queries
MATCHES = ("all", "exactly", "any")


@dataclass(frozen=True)
class OptimadeQuery:
    """Search criteria, combined with AND. ``match``: entries containing ``all`` the
    elements (and maybe others), ``exactly`` these elements, or ``any`` of them."""

    elements: tuple[str, ...] = ()
    match: str = "all"
    nelements_min: int | None = None
    nelements_max: int | None = None
    formula: str = ""  # reduced formula in any order: TiO2, O2Ti
    nsites_max: int | None = None
    spacegroup: int | None = None  # International Tables number; not every provider has it
    raw: str = ""  # an OPTIMADE filter, ANDed with the rest (experts)


def reduced_formula(text: str) -> str:
    """OPTIMADE's ``chemical_formula_reduced``: elements in alphabetical order, counts divided
    by their greatest common divisor, 1 omitted (``TiO2`` → ``O2Ti``)."""
    from ase.formula import Formula

    text = text.strip()
    try:
        counts = Formula(text).count()
    except ValueError as exc:
        raise OptimadeError(f"'{text}' is not a chemical formula ({exc}).") from None
    if not counts or any(symbol not in atomic_numbers or symbol == "X" for symbol in counts):
        raise OptimadeError(f"'{text}' is not a chemical formula: use symbols like TiO2.")
    divisor = math.gcd(*counts.values())
    return "".join(
        symbol + (str(n // divisor) if n // divisor != 1 else "")
        for symbol, n in sorted(counts.items())
    )


def query_issues(query: OptimadeQuery) -> list[Issue]:
    issues: list[Issue] = []
    bad = [e for e in query.elements if e not in chemical_symbols[1:]]
    if bad:
        issues.append(
            Issue(
                "error",
                "optimade.element",
                f"Unknown element{'s' if len(bad) > 1 else ''} {', '.join(bad)}: use chemical "
                "symbols such as Pt or O (capital first letter).",
                "elements",
            )
        )
    if query.match not in MATCHES:
        issues.append(
            Issue("error", "optimade.match", f"match must be one of {', '.join(MATCHES)}.", "match")
        )
    if query.match == "exactly" and not query.elements and not issues:
        issues.append(
            Issue("error", "optimade.match", "Give the elements to match exactly.", "elements")
        )
    lo, hi = query.nelements_min, query.nelements_max
    if (lo is not None and lo < 1) or (hi is not None and hi < 1):
        issues.append(
            Issue("error", "optimade.nelements", "Numbers of elements start at 1.", "nelements")
        )
    elif lo is not None and hi is not None and lo > hi:
        issues.append(
            Issue(
                "error",
                "optimade.nelements",
                f"The minimum number of elements ({lo}) is above the maximum ({hi}).",
                "nelements",
            )
        )
    if query.formula.strip():
        try:
            reduced_formula(query.formula)
        except OptimadeError as exc:
            issues.append(Issue("error", "optimade.formula", str(exc), "formula"))
    if query.nsites_max is not None and query.nsites_max < 1:
        issues.append(
            Issue("error", "optimade.nsites", "The maximum number of sites must be ≥ 1.", "nsites")
        )
    if query.spacegroup is not None and not 1 <= query.spacegroup <= 230:
        issues.append(
            Issue(
                "error",
                "optimade.spacegroup",
                f"Space group {query.spacegroup} does not exist: numbers run from 1 to 230.",
                "spacegroup",
            )
        )
    if '"' in query.raw and query.raw.count('"') % 2:
        issues.append(Issue("error", "optimade.raw", "The filter has an unclosed quote.", "raw"))
    if not issues and not filter_text(query):
        issues.append(
            Issue(
                "error",
                "optimade.empty",
                "Give at least one criterion (elements, formula or a filter): an empty search "
                "would ask for whole databases.",
                "elements",
            )
        )
    return issues


def filter_text(query: OptimadeQuery) -> str:
    """The OPTIMADE filter for ``query`` (assumes :func:`query_issues` found no errors)."""
    parts: list[str] = []
    if query.elements:
        listed = ",".join(f'"{e}"' for e in query.elements)
        parts.append(f"elements HAS {'ANY' if query.match == 'any' else 'ALL'} {listed}")
    lo, hi = query.nelements_min, query.nelements_max
    if query.match == "exactly" and query.elements:
        lo = hi = len(set(query.elements))
    if lo is not None and lo == hi:
        parts.append(f"nelements={lo}")
    else:
        if lo is not None:
            parts.append(f"nelements>={lo}")
        if hi is not None:
            parts.append(f"nelements<={hi}")
    if query.formula.strip():
        parts.append(f'chemical_formula_reduced="{reduced_formula(query.formula)}"')
    if query.nsites_max is not None:
        parts.append(f"nsites<={query.nsites_max}")
    if query.spacegroup is not None:
        parts.append(f"space_group_it_number={query.spacegroup}")
    if query.raw.strip():
        parts.append(f"({query.raw.strip()})" if parts else query.raw.strip())
    return " AND ".join(parts)


# =========================================================================== answers
@dataclass(frozen=True)
class Entry:
    """One structure in a provider's answer: what a results table shows, plus the attributes
    :func:`to_structure` needs."""

    provider: str  # key
    id: str
    formula: str
    nsites: int | None
    nelements: int | None
    url: str  # the entry's own OPTIMADE address
    attributes: Mapping[str, Any] = field(repr=False, compare=False, default_factory=dict)


@dataclass(frozen=True)
class Page:
    provider: str
    entries: tuple[Entry, ...]
    total: int | None  # data_returned: all matches, not only this page
    next_url: str | None
    filter: str = ""

    @property
    def more(self) -> bool:
        return self.next_url is not None


def _download(url: str, timeout: float) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "pwgui", "Accept": "application/vnd.api+json, application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data: bytes = response.read()
    return data


def _get(p: Provider, url: str, fetch: Fetch | None, timeout: float) -> dict[str, Any]:
    """GET one OPTIMADE answer; every failure is an :class:`OptimadeError` naming ``p``."""
    try:
        data = (fetch or _download)(url, timeout)
    except urllib.error.HTTPError as exc:
        detail = _error_detail(exc)
        raise OptimadeError(
            f"{p.name} refused the query (HTTP {exc.code}){': ' + detail if detail else ''}. "
            f"{_refusal_hint(exc.code)}",
            p.key,
            "refused",
        ) from None
    except TimeoutError as exc:
        raise OptimadeError(_timeout_message(p, timeout), p.key, "timeout") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise OptimadeError(_timeout_message(p, timeout), p.key, "timeout") from None
        raise OptimadeError(
            f"Could not reach {p.name} ({p.host}): {exc.reason}. Check the connection, or "
            "search another database.",
            p.key,
            "unreachable",
        ) from None
    except OSError as exc:
        raise OptimadeError(
            f"The connection to {p.name} ({p.host}) failed: {exc}. Try again, or search "
            "another database.",
            p.key,
            "unreachable",
        ) from None
    try:
        answer = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        answer = None
    if isinstance(answer, dict) and "errors" in answer and "data" not in answer:
        detail = _detail(answer)
        raise OptimadeError(
            f"{p.name} refused the query{': ' + detail if detail else ''}. "
            "Remove that criterion or search another database.",
            p.key,
            "refused",
        )
    if not isinstance(answer, dict) or "data" not in answer:
        raise OptimadeError(
            f"{p.name} answered with something that is not an OPTIMADE response. Its address "
            f"({p.base_url}) may be wrong, or the service may be down: search another database.",
            p.key,
            "invalid",
        )
    return answer


def _timeout_message(p: Provider, timeout: float) -> str:
    return (
        f"{p.name} did not answer within {timeout:.0f} s. Try again later, narrow the search, "
        "or search another database."
    )


def _refusal_hint(code: int) -> str:
    if code in (400, 501):
        return "It may not support one of the criteria (such as the space group): remove it."
    if code == 404:
        return "Check the database's address."
    if code == 429:
        return "It limits how often it is asked: wait a minute."
    if code >= 500:
        return "The database has a problem: try again later, or search another one."
    return "Search another database."


def _detail(answer: Mapping[str, Any]) -> str:
    errors = answer.get("errors")
    if not isinstance(errors, list):
        return ""
    texts = [
        str(e.get("detail") or e.get("title") or "").strip() for e in errors if isinstance(e, dict)
    ]
    return "; ".join(t for t in texts if t)[:300]


def _error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read()
        answer = json.loads(body)
    except (OSError, ValueError, UnicodeDecodeError):
        return ""
    return _detail(answer) if isinstance(answer, dict) else ""


def _entry(p: Provider, item: Any) -> Entry | None:
    if not isinstance(item, dict) or "id" not in item:
        return None
    attributes = item.get("attributes") or {}
    if not isinstance(attributes, dict):
        attributes = {}
    entry_id = str(item["id"])
    formula = attributes.get("chemical_formula_reduced") or attributes.get(
        "chemical_formula_descriptive"
    )
    nsites = attributes.get("nsites")
    nelements = attributes.get("nelements")
    return Entry(
        p.key,
        entry_id,
        str(formula or ""),
        nsites if isinstance(nsites, int) else None,
        nelements if isinstance(nelements, int) else None,
        f"{p.base_url}/v1/structures/{urllib.parse.quote(entry_id, safe='')}",
        attributes,
    )


def _next_url(p: Provider, answer: Mapping[str, Any]) -> str | None:
    links = answer.get("links")
    if not isinstance(links, dict):
        return None
    nxt = links.get("next")
    if isinstance(nxt, dict):
        nxt = nxt.get("href")
    if not isinstance(nxt, str) or not nxt:
        return None
    parts = urllib.parse.urlsplit(nxt)
    if parts.netloc and parts.netloc != p.host:
        return None  # never follow a link to another site
    base = urllib.parse.urlsplit(p.base_url)
    if not parts.netloc:
        return urllib.parse.urljoin(p.base_url + "/", nxt)
    if base.scheme == "https" and parts.scheme == "http":
        parts = parts._replace(scheme="https")
    return urllib.parse.urlunsplit(parts)


def _page(p: Provider, answer: Mapping[str, Any], filter_: str) -> Page:
    data = answer.get("data")
    items = data if isinstance(data, list) else []
    entries = tuple(e for e in (_entry(p, item) for item in items) if e is not None)
    meta = answer.get("meta")
    total = meta.get("data_returned") if isinstance(meta, dict) else None
    return Page(
        p.key,
        entries,
        total if isinstance(total, int) else None,
        _next_url(p, answer),
        filter_,
    )


def search(
    p: Provider,
    query: OptimadeQuery,
    page_limit: int = DEFAULT_PAGE_LIMIT,
    fetch: Fetch | None = None,
    timeout: float = TIMEOUT_S,
) -> Page:
    """The first page of ``p``'s matches for ``query``."""
    errors = [i for i in query_issues(query) if i.level == "error"]
    if errors:
        raise OptimadeError(errors[0].message, p.key, "query")
    filter_ = filter_text(query)
    params = {
        "filter": filter_,
        "response_fields": ",".join(RESPONSE_FIELDS),
        "page_limit": str(max(1, min(page_limit, MAX_PAGE_LIMIT))),
    }
    url = f"{p.base_url}/v1/structures?{urllib.parse.urlencode(params)}"
    return _page(p, _get(p, url, fetch, timeout), filter_)


def next_page(
    p: Provider, page: Page, fetch: Fetch | None = None, timeout: float = TIMEOUT_S
) -> Page:
    """The page after ``page`` (an error if there is none)."""
    if page.next_url is None:
        raise OptimadeError(f"{p.name} has no more results for this search.", p.key, "query")
    return _page(p, _get(p, page.next_url, fetch, timeout), page.filter)


def search_many(
    chosen: Sequence[Provider],
    query: OptimadeQuery,
    page_limit: int = DEFAULT_PAGE_LIMIT,
    fetch: Fetch | None = None,
    timeout: float = TIMEOUT_S,
) -> dict[str, Page | OptimadeError]:
    """Ask every provider in ``chosen`` at once; each key holds its page or its error."""
    if not chosen:
        return {}
    with ThreadPoolExecutor(max_workers=min(len(chosen), 8)) as pool:
        futures = {p.key: pool.submit(search, p, query, page_limit, fetch, timeout) for p in chosen}
        results: dict[str, Page | OptimadeError] = {}
        for key, future in futures.items():
            try:
                results[key] = future.result()
            except OptimadeError as exc:
                results[key] = exc
    return results


def get_entry(
    p: Provider, entry_id: str, fetch: Fetch | None = None, timeout: float = TIMEOUT_S
) -> Entry:
    """One entry by its id (``mp-126``)."""
    params = {"response_fields": ",".join(RESPONSE_FIELDS)}
    url = (
        f"{p.base_url}/v1/structures/{urllib.parse.quote(entry_id, safe='')}?"
        f"{urllib.parse.urlencode(params)}"
    )
    answer = _get(p, url, fetch, timeout)
    data = answer.get("data")
    item = data[0] if isinstance(data, list) and data else data
    entry = _entry(p, item)
    if entry is None:
        raise OptimadeError(f"{p.name} has no structure '{entry_id}'.", p.key, "entry")
    return entry


# =========================================================================== conversion
def _sites(entry: Entry) -> tuple[list[str], list[Issue]]:
    """Elements per site, and the issues that make the entry unusable."""
    a = entry.attributes
    issues: list[Issue] = []

    def refuse(code: str, message: str) -> tuple[list[str], list[Issue]]:
        return [], [*issues, Issue("error", code, f"{entry.id}: {message}", "entry")]

    dims = a.get("dimension_types")
    if isinstance(dims, list) and list(dims) != [1, 1, 1]:
        periodic = sum(1 for d in dims if d == 1)
        return refuse(
            "optimade.dimensions",
            f"periodic in {periodic} direction{'s' if periodic != 1 else ''} only. QE needs a "
            "3D cell: such entries (molecules, slabs, wires) are not imported.",
        )
    if a.get("assemblies"):
        return refuse(
            "optimade.disorder",
            "the structure is a set of alternative arrangements (assemblies). Choose an "
            "ordered entry.",
        )
    features = a.get("structure_features") or []
    if isinstance(features, list) and "disorder" in features:
        return refuse(
            "optimade.disorder",
            "the structure is disordered (partial occupancies). PWGui does not guess an "
            "ordering: choose an ordered entry, or order it yourself and import the file.",
        )
    lattice = a.get("lattice_vectors")
    positions = a.get("cartesian_site_positions")
    at_sites = a.get("species_at_sites")
    species = a.get("species")
    if not (
        isinstance(lattice, list)
        and len(lattice) == 3
        and all(isinstance(v, list) and len(v) == 3 and None not in v for v in lattice)
        and isinstance(positions, list)
        and isinstance(at_sites, list)
        and isinstance(species, list)
        and len(positions) == len(at_sites) > 0
    ):
        return refuse(
            "optimade.incomplete",
            "the database did not send a complete structure (cell, positions and species).",
        )
    by_name: dict[str, str] = {}
    for s in species:
        if not isinstance(s, dict) or "name" not in s:
            continue
        symbols = [x for x in s.get("chemical_symbols") or [] if x != "vacancy"]
        concentration = s.get("concentration") or []
        if len(symbols) != 1 or len(s.get("chemical_symbols") or []) != 1:
            return refuse(
                "optimade.disorder",
                f"site species '{s['name']}' mixes {', '.join(s.get('chemical_symbols') or [])}"
                " (partial occupancy). Choose an ordered entry.",
            )
        if concentration and abs(float(sum(concentration)) - 1.0) > 1e-6:
            return refuse(
                "optimade.disorder",
                f"species '{s['name']}' has occupancy {sum(concentration):g}. Choose an ordered "
                "entry.",
            )
        if symbols[0] not in atomic_numbers or symbols[0] == "X":
            return refuse(
                "optimade.incomplete", f"species '{s['name']}' is not a chemical element."
            )
        by_name[str(s["name"])] = symbols[0]
    elements = []
    for name in at_sites:
        if name not in by_name:
            return refuse("optimade.incomplete", f"site species '{name}' is not described.")
        elements.append(by_name[name])
    return elements, issues


def entry_issues(entry: Entry) -> list[Issue]:
    """Why ``entry`` cannot be imported (errors) or needs a look (warnings)."""
    elements, issues = _sites(entry)
    if not elements:
        return issues
    a = entry.attributes
    try:
        cell = np.array(a["lattice_vectors"], float)
        positions = np.array(a["cartesian_site_positions"], float)
    except (TypeError, ValueError):
        return [
            *issues,
            Issue(
                "error", "optimade.incomplete", f"{entry.id}: positions are not numbers.", "entry"
            ),
        ]
    if abs(float(np.linalg.det(cell))) < 1e-6:
        return [
            *issues,
            Issue("error", "optimade.incomplete", f"{entry.id}: the cell has no volume.", "entry"),
        ]
    if 1 < len(elements) <= DISTANCE_CHECK_MAX_SITES:
        from ase.geometry import get_distances

        _, d = get_distances(positions, cell=cell, pbc=True)
        d[np.diag_indices_from(d)] = np.inf
        closest = float(d.min())
        if closest < MIN_DISTANCE:
            issues.append(
                Issue(
                    "warning",
                    "optimade.overlap",
                    f"{entry.id}: two sites are {closest:.2f} Å apart, probably the same atom "
                    "listed twice. Check the structure before using it.",
                    "entry",
                )
            )
    return issues


def to_structure(entry: Entry, retrieved: _dt.date | None = None) -> Structure:
    """The entry as a structure; its provenance names the database, id and address."""
    errors = [i for i in entry_issues(entry) if i.level == "error"]
    if errors:
        raise OptimadeError(errors[0].message, entry.provider, "entry")
    elements, _ = _sites(entry)
    a = entry.attributes
    p_name = next((p.name for p in PROVIDERS if p.key == entry.provider), entry.provider)
    try:
        return Structure(
            cell=np.array(a["lattice_vectors"], float),
            positions=np.array(a["cartesian_site_positions"], float),
            numbers=np.array([atomic_numbers[e] for e in elements]),
            label=f"{entry.formula or ''.join(sorted(set(elements)))} ({p_name} {entry.id})",
            provenance={
                "source": "optimade",
                "provider": entry.provider,
                "database": p_name,
                "id": entry.id,
                "url": entry.url,
                "retrieved": (retrieved or _dt.date.today()).isoformat(),
            },
        )
    except PwguiError as exc:
        raise OptimadeError(f"{entry.id}: {exc}", entry.provider, "entry") from None


__all__ = [
    "DEFAULT_PAGE_LIMIT",
    "PROVIDERS",
    "RESPONSE_FIELDS",
    "Entry",
    "OptimadeQuery",
    "Page",
    "Provider",
    "entry_issues",
    "entry_page",
    "filter_text",
    "get_entry",
    "next_page",
    "provider",
    "providers",
    "query_issues",
    "reduced_formula",
    "search",
    "search_many",
    "to_structure",
]
