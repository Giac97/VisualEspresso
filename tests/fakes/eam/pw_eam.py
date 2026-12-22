# SPDX-License-Identifier: GPL-3.0-or-later
"""A pw.x stand-in whose energies come from a synthetic EAM potential (Fe, O).

``pw_eam.py -in pw.in``: reads the structure with ASE, evaluates ``potential.write_setfl``'s
potential with ASE's EAM calculator and writes what PWGui reads of a converged SCF: a pw.out
(``!`` line, ``JOB DONE.``) and ``out/<prefix>.save/data-file-schema.xml`` with the energy and
structure in Hartree atomic units. Only SCF runs of Fe and O cells; anything else is an error,
like a real pw.x with a bad input. Deterministic, a fraction of a second per run.
"""

from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ase.calculators.eam import EAM
from ase.io import read

from pwgui.units import BOHR_ANG, HA_EV, RY_EV
from tests.fakes.eam.potential import ELEMENTS, write_setfl


def main(argv: list[str]) -> int:
    text = Path(argv[argv.index("-in") + 1]).read_text(encoding="utf-8")
    match = re.search(r"prefix\s*=\s*'([^']*)'", text)
    prefix = match.group(1) if match else "pwscf"
    outdir = re.search(r"outdir\s*=\s*'([^']*)'", text)
    save = Path(outdir.group(1) if outdir else "out") / f"{prefix}.save"
    atoms = read(argv[argv.index("-in") + 1], format="espresso-in")
    unknown = sorted(set(atoms.get_chemical_symbols()) - set(ELEMENTS))
    if unknown:
        Path("CRASH").write_text(
            f"     Error in routine fake_eam (1):\n     no EAM for {unknown}\n"
        )
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        atoms.calc = EAM(potential=str(write_setfl(Path(tmp) / "fe_o.eam.alloy")), form="alloy")
        energy_ev = float(atoms.get_potential_energy())
    print("     Program PWSCF v.7.5 starts on  1Jan2026 at  0: 0: 0")
    print(f"     number of atoms/cell      = {len(atoms):12d}")
    print(f"!    total energy              = {energy_ev / RY_EV:17.8f} Ry")
    print("     convergence has been achieved in   1 iterations")
    print("     JOB DONE.")
    cell = "".join(
        f"<a{i + 1}>{' '.join(f'{x / BOHR_ANG:.12e}' for x in row)}</a{i + 1}>"
        for i, row in enumerate(atoms.cell[:])
    )
    sites = "".join(
        f'<atom name="{s}" index="{i + 1}">{" ".join(f"{x / BOHR_ANG:.12e}" for x in p)}</atom>'
        for i, (s, p) in enumerate(zip(atoms.get_chemical_symbols(), atoms.positions, strict=True))
    )
    save.mkdir(parents=True, exist_ok=True)
    (save / "data-file-schema.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<qes:espresso xmlns:qes="http://www.quantum-espresso.org/ns/qes/qes-1.0">'
        '<general_info><creator NAME="PWSCF" VERSION="7.5"/></general_info><output>'
        "<convergence_info><scf_conv><convergence_achieved>true</convergence_achieved>"
        "<n_scf_steps>1</n_scf_steps></scf_conv></convergence_info>"
        f'<atomic_structure nat="{len(atoms)}"><atomic_positions>{sites}</atomic_positions>'
        f"<cell>{cell}</cell></atomic_structure>"
        f"<total_energy><etot>{energy_ev / HA_EV:.12f}</etot></total_energy>"
        "<dft><functional>PBE</functional></dft></output><exit_status>0</exit_status></qes:espresso>\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
