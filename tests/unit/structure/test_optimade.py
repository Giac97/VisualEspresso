# SPDX-License-Identifier: GPL-3.0-or-later
"""OPTIMADE client on recorded answers (tests/data/optimade); never the network."""

import copy
import dataclasses
import io
import json
import urllib.error
import urllib.parse
from pathlib import Path

import numpy as np
import pytest

from pwgui.config import Config
from pwgui.core.structure import optimade
from pwgui.core.structure.optimade import (
    Entry,
    OptimadeQuery,
    entry_issues,
    filter_text,
    get_entry,
    next_page,
    provider,
    providers,
    query_issues,
    reduced_formula,
    search,
    search_many,
    to_structure,
)
from pwgui.errors import ConfigError, OptimadeError

DATA = Path(__file__).parents[2] / "data" / "optimade"
MP, ALEX, COD = provider("mp"), provider("alexandria"), provider("cod")
PT = OptimadeQuery(elements=("Pt",), nelements_max=1)


def recorded(name: str) -> bytes:
    return (DATA / f"{name}.json").read_bytes()


class Fake:
    """Answers by host from recorded files; remembers every URL asked."""

    def __init__(self, **answers: bytes | Exception) -> None:
        self.answers = answers
        self.urls: list[str] = []

    def __call__(self, url: str, timeout: float) -> bytes:
        self.urls.append(url)
        host = urllib.parse.urlsplit(url).netloc
        for p in optimade.PROVIDERS:
            if p.host == host:
                answer = self.answers[p.key]
                if isinstance(answer, Exception):
                    raise answer
                return answer
        raise AssertionError(url)


def recorded_fake() -> Fake:
    return Fake(mp=recorded("mp_pt"), alexandria=recorded("alexandria_pt"), cod=recorded("cod_pt"))


def http_error(code: int, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://x", code, "refused", None, io.BytesIO(body))  # type: ignore[arg-type]


def first(name: str, key: str) -> Entry:
    return search(provider(key), PT, fetch=Fake(**{key: recorded(name)})).entries[0]


def modified(entry: Entry, **changes) -> Entry:
    attributes = copy.deepcopy(dict(entry.attributes))
    attributes.update(changes)
    return Entry(
        entry.provider,
        entry.id,
        entry.formula,
        entry.nsites,
        entry.nelements,
        entry.url,
        attributes,
    )


# ----------------------------------------------------------------------------- filters
@pytest.mark.parametrize(
    ("query", "text"),
    [
        (PT, 'elements HAS ALL "Pt" AND nelements<=1'),
        (OptimadeQuery(("Pt", "O"), "exactly"), 'elements HAS ALL "Pt","O" AND nelements=2'),
        (OptimadeQuery(("Pt", "Pd"), "any"), 'elements HAS ANY "Pt","Pd"'),
        (
            OptimadeQuery(("Ti",), nelements_min=2, nelements_max=3, nsites_max=12),
            'elements HAS ALL "Ti" AND nelements>=2 AND nelements<=3 AND nsites<=12',
        ),
        (
            OptimadeQuery(formula="TiO2", spacegroup=136),
            'chemical_formula_reduced="O2Ti" AND space_group_it_number=136',
        ),
        (
            OptimadeQuery(("Si",), raw="nsites<4 OR nsites>8"),
            'elements HAS ALL "Si" AND (nsites<4 OR nsites>8)',
        ),
        (OptimadeQuery(raw='elements HAS "C"'), 'elements HAS "C"'),
        (OptimadeQuery(nelements_min=2, nelements_max=2), "nelements=2"),
    ],
)
def test_filter_text(query, text) -> None:
    assert query_issues(query) == []
    assert filter_text(query) == text


@pytest.mark.parametrize(
    ("text", "reduced"),
    [("TiO2", "O2Ti"), ("Pt4", "Pt"), ("Fe2O3", "Fe2O3"), ("C6H12O6", "CH2O"), ("O2Ti", "O2Ti")],
)
def test_reduced_formula(text, reduced) -> None:
    assert reduced_formula(text) == reduced


@pytest.mark.parametrize("text", ["Xy2", "tio2", "", "Ti(O"])
def test_reduced_formula_refuses(text) -> None:
    with pytest.raises(OptimadeError):
        reduced_formula(text)


@pytest.mark.parametrize(
    ("query", "code"),
    [
        (OptimadeQuery(("Pt", "Qq")), "optimade.element"),
        (OptimadeQuery(("pt",)), "optimade.element"),
        (OptimadeQuery(("Pt",), "some"), "optimade.match"),
        (OptimadeQuery(match="exactly", formula="Pt"), "optimade.match"),
        (OptimadeQuery(("Pt",), nelements_min=0), "optimade.nelements"),
        (OptimadeQuery(("Pt",), nelements_min=3, nelements_max=2), "optimade.nelements"),
        (OptimadeQuery(formula="Xy"), "optimade.formula"),
        (OptimadeQuery(("Pt",), nsites_max=0), "optimade.nsites"),
        (OptimadeQuery(("Pt",), spacegroup=231), "optimade.spacegroup"),
        (OptimadeQuery(raw='elements HAS "C'), "optimade.raw"),
        (OptimadeQuery(), "optimade.empty"),
    ],
)
def test_query_issues(query, code) -> None:
    assert [i.code for i in query_issues(query)] == [code]
    with pytest.raises(OptimadeError):
        search(MP, query, fetch=Fake())


# ----------------------------------------------------------------------------- answers
def test_search_materials_project() -> None:
    fake = recorded_fake()
    page = search(MP, PT, page_limit=2, fetch=fake)
    (url,) = fake.urls
    params = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    assert url.startswith("https://optimade.materialsproject.org/v1/structures?")
    assert params["filter"] == ['elements HAS ALL "Pt" AND nelements<=1']
    assert params["response_fields"] == [",".join(optimade.RESPONSE_FIELDS)]
    assert params["page_limit"] == ["2"]
    assert [e.id for e in page.entries] == ["mp-126", "mp-2646979"]
    assert (page.total, page.entries[0].formula, page.entries[0].nsites) == (3, "Pt", 1)
    assert page.entries[0].url == "https://optimade.materialsproject.org/v1/structures/mp-126"
    # MP's next link is http:// for an https:// query: followed over https only
    assert page.next_url.startswith("https://optimade.materialsproject.org/v1/structures?")


def test_next_links_as_strings_and_objects() -> None:
    fake = recorded_fake()
    cod = search(COD, PT, fetch=fake)
    alex = search(ALEX, PT, fetch=fake)
    assert cod.total == 17
    assert "page_offset=2" in cod.next_url  # {"href": ...}
    assert alex.total == 23
    assert "page_offset=2" in alex.next_url  # a plain string
    assert next_page(ALEX, alex, fetch=fake).entries
    assert fake.urls[-1] == alex.next_url


def test_next_page_stays_on_the_provider() -> None:
    answer = json.loads(recorded("alexandria_pt"))
    answer["links"]["next"] = "https://elsewhere.example/v1/structures?page_offset=2"
    page = search(ALEX, PT, fetch=Fake(alexandria=json.dumps(answer).encode()))
    assert page.next_url is None
    with pytest.raises(OptimadeError, match="no more results"):
        next_page(ALEX, page, fetch=Fake())


def test_relative_next_link() -> None:
    answer = json.loads(recorded("alexandria_pt"))
    answer["links"]["next"] = "v1/structures?page_offset=2"
    page = search(ALEX, PT, fetch=Fake(alexandria=json.dumps(answer).encode()))
    assert page.next_url == "https://alexandria.icams.rub.de/pbe/v1/structures?page_offset=2"


@pytest.mark.parametrize(
    ("failure", "message", "reason"),
    [
        (
            http_error(400, recorded("alexandria_error_400")),
            "Alexandria (PBE) refused the query (HTTP 400): 'space_group_it_number' is not a "
            "known or searchable quantity. It may not support",
            "refused",
        ),
        (http_error(429, b"slow down"), "(HTTP 429). It limits how often", "refused"),
        (TimeoutError("timed out"), "did not answer within 30 s", "timeout"),
        (urllib.error.URLError(TimeoutError()), "did not answer within 30 s", "timeout"),
        (
            urllib.error.URLError("Name or service not known"),
            "Could not reach Alexandria (PBE)",
            "unreachable",
        ),
        (
            ConnectionResetError("reset by peer"),
            "The connection to Alexandria (PBE)",
            "unreachable",
        ),
    ],
)
def test_failures_name_the_provider(failure, message, reason) -> None:
    with pytest.raises(OptimadeError, match=r"search another database|remove it|wait") as info:
        search(ALEX, PT, fetch=Fake(alexandria=failure))
    assert message in str(info.value)
    assert info.value.provider == "alexandria"
    assert info.value.reason == reason


def test_refusal_in_a_json_body() -> None:
    refusal = "COD refused the query: queries are not supported"
    with pytest.raises(OptimadeError, match=refusal) as info:
        search(COD, PT, fetch=Fake(cod=recorded("cod_error_501")))
    assert info.value.reason == "refused"


@pytest.mark.parametrize("body", [b"<html>Bad gateway</html>", b'{"meta": {}}', b"[]"])
def test_malformed_answers(body) -> None:
    with pytest.raises(OptimadeError, match="not an OPTIMADE response") as info:
        search(MP, PT, fetch=Fake(mp=body))
    assert info.value.reason == "invalid"


def test_query_errors_and_no_more_pages() -> None:
    with pytest.raises(OptimadeError) as info:
        search(MP, OptimadeQuery(), fetch=Fake())
    assert info.value.reason == "query"
    page = search(MP, PT, fetch=Fake(mp=recorded("mp_pt")))
    last = dataclasses.replace(page, next_url=None)
    with pytest.raises(OptimadeError, match="no more results") as info:
        next_page(MP, last, fetch=Fake())
    assert info.value.reason == "query"


def test_entry_pages() -> None:
    mp = first("mp_pt", "mp")
    assert optimade.entry_page(mp) == "https://next-gen.materialsproject.org/materials/mp-126"
    cod = first("cod_pt", "cod")
    assert optimade.entry_page(cod) == "https://www.crystallography.net/cod/1011103.html"
    alex = first("alexandria_pt", "alexandria")
    assert optimade.entry_page(alex) == alex.url  # no page for people: the OPTIMADE address
    assert alex.url.startswith("https://alexandria.icams.rub.de/pbe/v1/structures/")


def test_one_failing_provider_does_not_block_the_others() -> None:
    fake = Fake(mp=recorded("mp_pt"), alexandria=TimeoutError(), cod=recorded("cod_pt"))
    results = search_many([MP, ALEX, COD], PT, fetch=fake)
    assert list(results) == ["mp", "alexandria", "cod"]
    assert isinstance(results["alexandria"], OptimadeError)
    assert results["mp"].entries[0].id == "mp-126"
    assert results["cod"].entries[0].id == "1011103"
    assert search_many([], PT, fetch=fake) == {}


def test_get_entry() -> None:
    answer = json.loads(recorded("mp_pt"))
    answer["data"] = answer["data"][0]  # one entry: data is an object
    fake = Fake(mp=json.dumps(answer).encode())
    entry = get_entry(MP, "mp-126", fetch=fake)
    assert entry.id == "mp-126"
    assert fake.urls[0].startswith("https://optimade.materialsproject.org/v1/structures/mp-126?")
    answer["data"] = []
    with pytest.raises(OptimadeError, match="no structure 'mp-1'"):
        get_entry(MP, "mp-1", fetch=Fake(mp=json.dumps(answer).encode()))


def test_tests_never_reach_the_network() -> None:
    with pytest.raises(AssertionError, match="a test tried to query"):
        search(MP, PT)


# ----------------------------------------------------------------------------- structures
def test_to_structure_materials_project() -> None:
    entry = first("mp_pt", "mp")
    s = to_structure(entry)
    assert (s.nat, s.formula, s.label) == (1, "Pt", "Pt (Materials Project mp-126)")
    assert s.volume == pytest.approx(3.9431**3 / 4, rel=1e-3)
    assert dict(s.provenance) | {"retrieved": ""} == {
        "source": "optimade",
        "provider": "mp",
        "database": "Materials Project",
        "id": "mp-126",
        "url": "https://optimade.materialsproject.org/v1/structures/mp-126",
        "retrieved": "",
    }


def test_to_structure_cod_species_per_site() -> None:
    s = to_structure(first("cod_pt", "cod"))
    assert s.nat == 4
    assert s.kinds == ("Pt",) * 4  # Pt1, Pt1_49_555, …: elements, not labels
    d = s.to_ase().get_all_distances(mic=True)
    assert d[d > 0].min() == pytest.approx(3.944 / np.sqrt(2), abs=1e-3)
    assert entry_issues(first("cod_pt", "cod")) == []


def test_to_structure_alexandria() -> None:
    s = to_structure(first("alexandria_pt", "alexandria"))
    assert (s.nat, s.label) == (2, "Pt (Alexandria (PBE) agm002180024)")


def species(name: str, symbols: list[str], concentration: list[float]) -> dict:
    return {"name": name, "chemical_symbols": symbols, "concentration": concentration}


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"species": [species("Pt", ["Pt"], [0.5])]}, "optimade.disorder"),
        ({"species": [species("Pt", ["Pt", "Pd"], [0.5, 0.5])]}, "optimade.disorder"),
        ({"species": [species("Pt", ["Pt", "vacancy"], [0.9, 0.1])]}, "optimade.disorder"),
        ({"structure_features": ["disorder"]}, "optimade.disorder"),
        (
            {"assemblies": [{"sites_in_groups": [[0]], "group_probabilities": [1.0]}]},
            "optimade.disorder",
        ),
        ({"dimension_types": [1, 1, 0]}, "optimade.dimensions"),
        ({"cartesian_site_positions": None}, "optimade.incomplete"),
        ({"lattice_vectors": [[1, 0, 0], [0, 1, 0], [None, None, None]]}, "optimade.incomplete"),
        ({"species_at_sites": ["Q"]}, "optimade.incomplete"),
        ({"species": [species("Pt", ["X"], [1.0])]}, "optimade.incomplete"),
        ({"lattice_vectors": [[1, 0, 0], [2, 0, 0], [0, 0, 1]]}, "optimade.incomplete"),
    ],
)
def test_unusable_entries_are_refused(changes, code) -> None:
    entry = modified(first("mp_pt", "mp"), **changes)
    assert [i.code for i in entry_issues(entry)] == [code]
    with pytest.raises(OptimadeError, match="mp-126"):
        to_structure(entry)


def test_duplicate_sites_are_a_warning() -> None:
    entry = first("cod_pt", "cod")
    positions = [*entry.attributes["cartesian_site_positions"], [0.1, 0.0, 0.0]]
    entry = modified(
        entry,
        cartesian_site_positions=positions,
        species_at_sites=[*entry.attributes["species_at_sites"], "Pt1"],
    )
    assert [(i.level, i.code) for i in entry_issues(entry)] == [("warning", "optimade.overlap")]
    assert to_structure(entry).nat == 5


# ----------------------------------------------------------------------------- providers
def test_providers_and_config() -> None:
    assert [p.key for p in providers()] == ["mp", "alexandria", "cod", "oqmd"]
    assert [p.key for p in providers() if p.default] == ["mp", "alexandria", "cod"]
    config = Config().with_value(
        "optimade.providers",
        "https://example.org/optimade/ https://optimade.materialsproject.org/v1 https://x.org/v1",
    )
    assert config.optimade_providers == (
        "https://example.org/optimade",
        "https://optimade.materialsproject.org/v1",
        "https://x.org/v1",
    )
    extra = providers(config)[4:]
    assert [(p.key, p.base_url) for p in extra] == [
        ("custom:example.org", "https://example.org/optimade"),
        ("custom:x.org", "https://x.org"),
    ]
    assert provider("custom:x.org", config).name == "x.org"
    assert provider("https://x.org/", config).key == "custom:x.org"
    with pytest.raises(OptimadeError, match="Unknown database 'nope'"):
        provider("nope", config)
    with pytest.raises(ConfigError, match="not a web address"):
        Config().with_value("optimade.providers", "example.org")


def test_providers_survive_a_save(tmp_path) -> None:
    path = tmp_path / "c.toml"
    Config().with_value("optimade.providers", "https://example.org").save(path)
    assert Config.load_file(path).optimade_providers == ("https://example.org",)
    path.write_text('[optimade]\nproviders = ["example.org"]\n')
    with pytest.raises(ConfigError, match="not a web address"):
        Config.load_file(path)
