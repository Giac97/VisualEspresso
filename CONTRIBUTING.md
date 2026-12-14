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
lint-imports                 # pwgui.core must stay GUI-free
pytest -m "not qe"           # unit + GUI tests (GUI runs offscreen)
pytest -m qe                 # integration tests, need pw.x and PWGUI_TEST_PSEUDO_DIR
```

## Ground rules

* Read [`CLAUDE.md`](CLAUDE.md): it is the short version of the architecture rules and of the Quantum
  ESPRESSO pitfalls we already ran into. It applies to human contributors as well.
* `pwgui.core` never imports Qt. GUI code is a thin layer over core APIs.
* Every source file starts with `# SPDX-License-Identifier: GPL-3.0-or-later`.
* Bug fixes start with a failing test. New validation rules come with a positive and a negative test.
* Don't commit third-party pseudopotential files. Use the synthetic UPF headers in `tests/data/`.
* Use Conventional Commit messages: `feat(qe): …`, `fix(gui): …`, `test: …`, `docs: …`.
