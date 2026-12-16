# Recorded OPTIMADE answers

Real answers, recorded 2026-12-16 for `tests/unit/structure/test_optimade.py`. The client's
query was `elements HAS ALL "Pt" AND nelements=1` with `page_limit=2` and the client's
`response_fields` (the error answers added `space_group_it_number` or a
`structure_features` filter). Only the indentation was changed.

| File | Source | Licence of the data |
|---|---|---|
| `mp_pt.json` | Materials Project, https://optimade.materialsproject.org | CC BY 4.0 |
| `alexandria_pt.json` | Alexandria (PBE), https://alexandria.icams.rub.de/pbe | CC BY 4.0 |
| `alexandria_error_400.json` | the same, refusing `space_group_it_number` | CC BY 4.0 |
| `cod_pt.json` | Crystallography Open Database, https://www.crystallography.net/cod/optimade | CC0 |
| `cod_error_501.json` | the same, refusing a `structure_features` filter | CC0 |

Tests that need other cases (disorder, missing fields) alter these entries in memory.
Never add made-up answers here.
