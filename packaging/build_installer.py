# SPDX-License-Identifier: GPL-3.0-or-later
"""Build PWGui's installer for Linux (x86-64): one ``.sh`` file with the GUI, the codes and MPI.

    conda create -n constructor -c conda-forge constructor
    python packaging/build_installer.py --constructor PATH/TO/constructor --out DIR [--environ DIR]

It writes a ``construct.yaml`` into a work directory and runs conda's ``constructor`` on it. The
packages are resolved when the installer is built and are the same for everybody who uses it; their
exact list is written next to it. ``--environ`` is the directory with Environ's ``pw.x`` that
``packaging/build_environ.sh`` made; without it the installer has no implicit solvation.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "packaging"

#: PWGui's own dependencies, QE with the codes built on the same Open MPI, and conda, which the
#: installer needs to make the second environment
BASE = (
    "python=3.12",
    "pip",
    "conda",
    "numpy>=1.26",
    "scipy>=1.10",
    "ase>=3.23",
    "spglib>=2.1",
    "platformdirs>=4",
    "pyside6>=6.6",
    "pyvista>=0.43",
    "pyvistaqt>=0.11",
    "pyqtgraph>=0.13",
    "pymatgen>=2025.1",
    "qe=7.6=mpi_openmpi*",
    "bader=1.0.5",
    "boltztrap2",
    "phonopy>=2.30",
    "phono3py>=4.10",
    "ifermi>=0.3.9",
    "packmol",
    "tblite",
)
#: Yambo is built with Open MPI 4, QE with Open MPI 5: they cannot share an environment
YAMBO = ("yambo=5.3.0=double*",)


def version() -> str:
    text = (ROOT / "src" / "pwgui" / "__init__.py").read_text(encoding="utf-8")
    return next(line.split('"')[1] for line in text.splitlines() if line.startswith("__version__"))


def construct(files: dict[str, str]) -> dict[str, object]:
    """The content of ``construct.yaml`` (JSON is valid YAML)."""
    return {
        "name": "PWGui",
        "version": version(),
        "company": "PWGui contributors",
        "installer_type": "sh",
        "channels": ["https://conda.anaconda.org/conda-forge"],
        "specs": list(BASE),
        "extra_envs": {"yambo": {"specs": list(YAMBO), "menu_packages": []}},
        "menu_packages": [],
        "virtual_specs": ["__glibc>=2.28"],
        "license_file": str(ROOT / "LICENSE"),
        "post_install": str(HERE / "linux" / "post_install.sh"),
        "extra_files": [{source: target} for source, target in files.items()],
        "initialize_conda": False,
        "register_envs": False,
        "write_condarc": False,
        "default_prefix": "${HOME}/PWGui",
        "build_outputs": ["hash", "pkgs_list"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--constructor", default="constructor", help="constructor's program")
    parser.add_argument("--out", type=Path, required=True, help="where the installer goes")
    parser.add_argument("--environ", type=Path, help="directory with Environ's pw.x")
    parser.add_argument("--cache", type=Path, help="download cache of the packages")
    args = parser.parse_args(argv)

    out = args.out.resolve()
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    for old in work.glob("pwgui-*.whl"):
        old.unlink()
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--quiet", "--no-deps", "-w", str(work), str(ROOT)],
        check=True,
    )
    wheel = next(work.glob("pwgui-*.whl"))
    share = "share/pwgui"
    files = {
        str(wheel): f"{share}/{wheel.name}",
        str(HERE / "bundle.toml"): f"{share}/bundle.toml",
        str(HERE / "collect_licenses.py"): f"{share}/collect_licenses.py",
        str(HERE / "linux" / "uninstall.sh"): "uninstall.sh",
        str(ROOT / "LICENSE"): f"{share}/LICENSE",
        str(ROOT / "src/pwgui/gui/resources/pwgui.svg"): f"{share}/pwgui.svg",
    }
    if args.environ is not None:
        for path in sorted(p for p in args.environ.rglob("*") if p.is_file()):
            files[str(path.resolve())] = f"opt/environ/{path.relative_to(args.environ)}"
        extra = args.environ / "THIRD-PARTY-extra.txt"
        if extra.is_file():
            files[str(extra.resolve())] = f"{share}/{extra.name}"
    else:
        print("note: no --environ: this installer has no implicit solvation", file=sys.stderr)
    (work / "construct.yaml").write_text(json.dumps(construct(files), indent=2) + "\n")
    program = shutil.which(args.constructor)
    if program is None:
        raise SystemExit(f"constructor not found: {args.constructor}")
    command = [program, str(work), "--output-dir", str(out)]
    if args.cache is not None:
        command += ["--cache-dir", str(args.cache.resolve())]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
