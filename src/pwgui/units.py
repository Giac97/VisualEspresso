# SPDX-License-Identifier: GPL-3.0-or-later
"""Physical constants and unit conversions, identical to Quantum ESPRESSO's.

PWGui works internally in Å and eV (forces eV/Å, stress GPa), like ASE. QE works in Bohr and Rydberg
(``pw.out``) or Hartree (``data-file-schema.xml``). Conversions happen only at the QE boundary, with
the factors defined here.

The SI base values and derivations mirror ``upflib/constants.f90`` of QE 7.5 (CODATA 2018). ASE uses
CODATA 2014 by default, so its conversion factors differ in the 7th-9th significant digit. Use these
constants for QE quantities, so energies round-trip exactly.
"""

from __future__ import annotations

import math

# --- SI base values (QE 7.5 upflib/constants.f90) ---
H_PLANCK_SI = 6.62607015e-34  # J s
K_BOLTZMANN_SI = 1.380649e-23  # J/K
ELECTRONVOLT_SI = 1.602176634e-19  # J
ELECTRONMASS_SI = 9.1093837015e-31  # kg
HARTREE_SI = 4.3597447222071e-18  # J
RYDBERG_SI = HARTREE_SI / 2.0  # J
BOHR_RADIUS_SI = 0.529177210903e-10  # m
AMU_SI = 1.66053906660e-27  # kg
C_SI = 2.99792458e8  # m/s

# --- Derived exactly as in QE ---
HA_EV = HARTREE_SI / ELECTRONVOLT_SI  # QE AUTOEV  = 27.211386245988 eV
RY_EV = HA_EV / 2.0  # QE RYTOEV  = 13.605693122994 eV
BOHR_ANG = BOHR_RADIUS_SI * 100.0 * 1.0e8  # QE BOHR_RADIUS_ANGS = 0.529177210903 Å
AU_GPA = HARTREE_SI / BOHR_RADIUS_SI**3 / 1.0e9  # Ha/bohr^3 in GPa (QE AU_GPA)
RY_KBAR = 10.0 * AU_GPA / 2.0  # Ry/bohr^3 in kbar (QE RY_KBAR)
AU_SEC = H_PLANCK_SI / (2.0 * math.pi) / HARTREE_SI  # Hartree atomic time unit, s
RY_TIME_FS = 2.0 * AU_SEC * 1.0e15  # Rydberg atomic time unit (pw.x `dt`), fs ≈ 0.048378
K_BOLTZMANN_EV = K_BOLTZMANN_SI / ELECTRONVOLT_SI  # eV/K
AMU_RY = AMU_SI / ELECTRONMASS_SI / 2.0  # atomic mass unit in Rydberg mass units (QE AMU_RY)

# --- Conversion factors to PWGui's internal units ---
HA_BOHR_TO_EV_ANG = HA_EV / BOHR_ANG  # force: Ha/bohr → eV/Å (XML)
RY_BOHR_TO_EV_ANG = RY_EV / BOHR_ANG  # force: Ry/bohr → eV/Å (pw.out)
HA_BOHR3_TO_GPA = AU_GPA  # stress: Ha/bohr^3 → GPa (XML)
KBAR_TO_GPA = 0.1  # stress: kbar → GPa (pw.out)
EV_ANG3_TO_GPA = ELECTRONVOLT_SI / 1.0e-30 / 1.0e9  # stress: eV/Å^3 → GPa
