# Contributing to PWGui

Thanks for helping! PWGui is GPL-3.0-or-later. By contributing, you agree that your contributions are
licensed under the same terms.

## Development setup

```bash
conda env create -f environment.yml && conda activate pwgui
pip install -e ".[dev,gui]"
pre-commit install
```

## Checks (run before opening a pull request)

```bash
ruff check . && ruff format --check .
mypy
lint-imports                       # pwgui.core must stay GUI-free
python tools/check_spdx.py         # license headers
python tools/build_schema.py --check   # committed schema JSON matches the vendored .def files
pytest -m "not qe"                 # unit + GUI tests (GUI runs offscreen; QE replaced by a fake pw.x)
```

Integration tests run the real `pw.x`. They need it on `PATH`, plus the test pseudopotentials, which
are downloaded with pinned sha256 sums and never committed:

```bash
python tools/fetch_test_pseudos.py ~/.cache/pwgui-test-pseudo
PWGUI_TEST_PSEUDO_DIR=~/.cache/pwgui-test-pseudo pytest -m qe
# on 2 ranks: also set PWGUI_TEST_MPIRUN to the mpirun matching pw.x's MPI
```

After an intended change to the pw.x writer, regenerate the golden inputs and review the diff:
`PWGUI_UPDATE_GOLDEN=1 pytest tests/unit/qe/test_pw_input.py tests/unit/qe/test_options.py`.

The pw.out fixtures are real runs: `python tools/make_pw_out_fixtures.py PSEUDO_DIR --mpirun …` regenerates
them (`--only NAME` for one). Update the values pinned in `tests/unit/qe/test_pw_out.py` afterwards.

CI runs all of this: lint, a schema freshness check, unit and GUI tests on Python 3.11–3.13, and the
integration tests with conda-forge `qe` and Open MPI.

## Ground rules

* Read [`CLAUDE.md`](CLAUDE.md): it is the short version of the architecture rules and of the Quantum
  ESPRESSO pitfalls we already ran into. It applies to human contributors as well.
* `pwgui.core` never imports Qt. GUI code is a thin layer over core APIs.
* Every source file starts with `# SPDX-License-Identifier: GPL-3.0-or-later`.
* Bug fixes start with a failing test. New validation rules come with a positive and a negative test.
* Don't commit third-party pseudopotential files. Use the synthetic UPF headers in `tests/data/`.
* Use Conventional Commit messages: `feat(qe): …`, `fix(gui): …`, `test: …`, `docs: …`.
