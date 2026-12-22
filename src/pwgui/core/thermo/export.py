# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase diagram output as text (M5 WP6a)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from pwgui.core.thermo.diagram import Diagram


def write_csv(d: Diagram, path: str | Path) -> None:
    """The grid: axis values, stable phase, whether it lies in the stability window, Ω of every
    phase."""
    mesh = np.meshgrid(*d.grids, indexing="ij")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [*d.axes, "stable", "in_window", *[f"omega[{p.label}]" for p in d.system.phases]]
        )
        for idx in np.ndindex(d.stable.shape):
            w.writerow(
                [
                    *(f"{m[idx]:.8g}" for m in mesh),
                    d.system.phases[int(d.stable[idx])].label,
                    int(d.window[idx]),
                    *(f"{d.omega[(k, *idx)]:.8g}" for k in range(len(d.system.phases))),
                ]
            )
