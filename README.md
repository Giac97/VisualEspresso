# PWGui

A graphical environment for [Quantum ESPRESSO](https://www.quantum-espresso.org): build and import
structures, set up `pw.x` calculations with sensible defaults, run them, analyze the results, and export
ready-to-run input decks for use on other machines.

> **Status: pre-alpha.** The GUI skeleton and the project tooling are in place. The core library
> (input schema, writer, pseudopotential library, runner) is being built. See [`PLAN.md`](PLAN.md) for
> the roadmap and [`docs/implementation/M0.md`](docs/implementation/M0.md) for the current milestone.

## Install (development)

```bash
conda env create -f environment.yml      # conda-forge: Python, ASE, spglib, PySide6, VTK, test tools
conda activate pwgui
pip install -e ".[dev,gui]"
```

Quantum ESPRESSO is not bundled. Install it separately (your own build, a module on your cluster, or
`conda install -c conda-forge qe`), then point PWGui to it in **Edit → Preferences**.

## Run

```bash
pwgui-gui            # desktop application (or: python -m pwgui.gui)
pwgui --help         # command-line tools (growing with M0)
```

Set `PWGUI_NO_3D=1` to run without the OpenGL 3D view (for example over remote X or in CI).

## License

PWGui is free software, licensed under the **GNU General Public License v3.0 or later** (see `LICENSE`).
Quantum ESPRESSO is distributed separately under its own (GPL) license.
