# SPDX-License-Identifier: GPL-3.0-or-later
"""Regenerate the pw.out fixtures in ``tests/data/qe/out/`` with a real pw.x.

    python tools/make_pw_out_fixtures.py PSEUDO_DIR [--mpirun /usr/lib64/openmpi/bin/mpirun]
                                         [--out tests/data/qe/out] [--xml tests/data/qe/xml]
                                         [--only NAME ...]

The cases in ``XML_CASES`` also keep pw.x's ``data-file-schema.xml`` (as ``<name>.xml`` in the
``--xml`` directory): the fake pw.x replays it with the pw.out (``PWGUI_FAKE_XML``), so results
of a replayed vc-relax have the relaxed cell.

PSEUDO_DIR must hold the test pseudopotentials (``tools/fetch_test_pseudos.py``). Each case runs
in a temporary directory with ``pseudo_dir = 'pseudo'`` (a symlink), so the outputs contain no
local paths. The host name, which pw.out does not print, and the user's home are checked anyway.
After regenerating, update the values pinned in ``tests/unit/qe/test_pw_out.py``.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from ase.build import bulk

from pwgui.core.qe.options import CalcOptions, MdOptions, RelaxOptions, ScfOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.run.local import xml_path_for
from pwgui.core.structure.model import Structure

SI = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
SI_NC = "Si.pz-vbc.UPF"
FE = "Fe.pbe-spn-kjpaw_psl.0.2.1.UPF"
ROOT = Path(__file__).resolve().parents[1]
XML_CASES = ("si-vcrelax", "si-vcmd")


def _si(displace: tuple[float, float, float] = (0.0, 0.0, 0.0), a: float = 5.431) -> Structure:
    atoms = bulk("Si", "diamond", a=a)
    atoms.positions[1] += displace
    return Structure.from_ase(atoms, label="Si")


def _build(lib: PseudoLibrary, s: Structure, el: str, name: str, options: CalcOptions):
    return build_pw(s, {el: lib.get(name)}, options)


def cases(lib: PseudoLibrary) -> dict[str, Callable[[], PwCalculation]]:
    si_pp = lambda s, o: _build(lib, s, "Si", SI, o)  # noqa: E731

    def fe_spin() -> PwCalculation:
        atoms = bulk("Fe", "bcc", a=2.83)
        atoms.set_initial_magnetic_moments([2.5])
        options = CalcOptions(precision="low", kspacing=0.3)
        return _build(lib, Structure.from_ase(atoms, label="Fe"), "Fe", FE, options)

    def too_few_bands() -> PwCalculation:
        overrides = {"system": {"nbnd": 1}}
        options = CalcOptions(precision="low", occupations="fixed", overrides=overrides)
        return si_pp(_si(), options)

    def missing_pseudo() -> PwCalculation:
        calc = si_pp(_si(), CalcOptions(precision="low"))
        info = dataclasses.replace(calc.pseudos["Si"], path=Path("Si.missing.UPF"))
        return dataclasses.replace(calc, pseudos={"Si": info})

    def dynamics(calculation: str, thermostat: str) -> PwCalculation:
        options = CalcOptions(
            calculation=calculation,
            precision="low",
            ecutwfc_ry=12,
            ecutrho_ry=48,
            kspacing=0.9,
            md=MdOptions(steps=12, thermostat=thermostat, temperature_k=600, coupling_fs=5),
        )
        return _build(lib, _si((0.05, 0.0, -0.03)), "Si", SI_NC, options)

    return {
        "si-md": lambda: dynamics("md", "svr"),
        "si-vcmd": lambda: dynamics("vc-md", "rescaling"),
        "si-relax": lambda: si_pp(
            _si((0.05, 0.0, -0.03)), CalcOptions(calculation="relax", precision="low")
        ),
        "si-vcrelax": lambda: si_pp(
            _si(a=5.431 * 1.02), CalcOptions(calculation="vc-relax", precision="low")
        ),
        "fe-spin": fe_spin,
        "si-scf-maxstep": lambda: si_pp(
            _si(), CalcOptions(precision="low", scf=ScfOptions(max_steps=3))
        ),
        "si-relax-nstep": lambda: si_pp(
            _si((0.15, 0.0, -0.1)),
            CalcOptions(calculation="relax", precision="low", relax=RelaxOptions(max_steps=2)),
        ),
        "si-too-few-bands": too_few_bands,
        "si-missing-pseudo": missing_pseudo,
    }


def run(
    calc: PwCalculation, pseudo_dir: Path, mpirun: str | None, np: int
) -> tuple[str, str | None]:
    """(pw.out, data-file-schema.xml or None)."""
    calc = dataclasses.replace(calc, pseudo_dir=Path("pseudo"))
    with tempfile.TemporaryDirectory(prefix="pwgui-fixture-") as tmp:
        work = Path(tmp)
        (work / "pseudo").symlink_to(pseudo_dir.resolve())
        (work / "pw.in").write_text(calc.to_text(force=True))
        command = ["pw.x", "-in", "pw.in"]
        env = dict(os.environ, OMP_NUM_THREADS="1")
        if mpirun:
            command = [mpirun, "-np", str(np), *command]
            env["PATH"] = f"{Path(mpirun).parent}{os.pathsep}{env['PATH']}"
        with (work / "pw.out").open("w") as out:
            subprocess.run(command, cwd=work, env=env, stdout=out, stderr=subprocess.DEVNULL)
        xml = xml_path_for(calc, work)
        return (work / "pw.out").read_text(), xml.read_text() if xml.is_file() else None


def check_private(name: str, text: str) -> None:
    for secret in {str(Path.home()), socket.gethostname()}:
        if secret and secret in text:
            raise SystemExit(f"{name}: pw.out contains {secret!r}; not writing it.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pseudo_dir", type=Path)
    parser.add_argument("--mpirun", help="MPI launcher (2 processes); default: serial")
    parser.add_argument("--np", type=int, default=2)
    parser.add_argument("--out", type=Path, default=ROOT / "tests" / "data" / "qe" / "out")
    parser.add_argument("--xml", type=Path, default=ROOT / "tests" / "data" / "qe" / "xml")
    parser.add_argument("--only", nargs="*", help="case names (default: all)")
    args = parser.parse_args(argv)
    if shutil.which("pw.x") is None:
        print("pw.x is not on PATH.", file=sys.stderr)
        return 1
    lib = PseudoLibrary([args.pseudo_dir])
    lib.refresh()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, make in cases(lib).items():
        if args.only and name not in args.only:
            continue
        text, xml = run(make(), args.pseudo_dir, args.mpirun, args.np)
        check_private(name, text)
        if name in XML_CASES:
            if xml is None:
                raise SystemExit(f"{name}: pw.x wrote no data-file-schema.xml.")
            check_private(f"{name}.xml", xml)
            (args.xml / f"{name}.xml").write_text(xml)
        (args.out / f"{name}.out").write_text(text)
        done = "JOB DONE" in text
        print(f"{name}: {len(text.splitlines())} lines{'' if done else ' (no JOB DONE)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
