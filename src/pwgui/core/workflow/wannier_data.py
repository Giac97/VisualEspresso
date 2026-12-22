# SPDX-License-Identifier: GPL-3.0-or-later
"""Wannier functions from a workflow's ``w90`` step (M5 WP7): centres, spreads, the spread's
convergence and the interpolated bands, with their deviation from the DFT bands at the same
k-points (the ``wbands`` step) inside the frozen window.

Read from the step directories when shown (the analysis arrays in ``results.json.gz``, the
``.win`` file and the ``wbands`` XML), so nothing but the run's own files is needed. File I/O:
off the GUI thread.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.electronic import read_bands
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import Workflow
from pwgui.errors import PwguiError, WorkflowError


@dataclass(frozen=True)
class BandDeviation:
    """Interpolated minus DFT eigenvalues (eV) of the bands inside the window."""

    max_ev: float
    rms_ev: float
    bands: int  # Wannier bands compared
    window_max_ev: float | None  # dis_froz_max; None: every band (isolated)


@dataclass(frozen=True)
class WannierData:
    """A workflow's Wannier90 results. ``arrays`` is None until the step has been analyzed
    (``error`` says why)."""

    name: str
    step: str
    state: str
    structure: Structure
    arrays: dict[str, Any] | None
    summary: dict[str, Any]
    dft_energies_ev: NDArray[np.float64] | None = None  # (n_k, n_bands) at the interpolation points
    deviation: BandDeviation | None = None
    deviation_error: str = ""
    error: str = ""

    @property
    def centres(self) -> NDArray[np.float64]:
        return np.asarray((self.arrays or {}).get("centres", []), dtype=float).reshape(-1, 3)

    @property
    def spreads(self) -> NDArray[np.float64]:
        return np.asarray((self.arrays or {}).get("spreads", []), dtype=float)


def band_deviation(
    wannier_ev: NDArray[np.float64], dft_ev: NDArray[np.float64], froz_max_ev: float | None
) -> BandDeviation:
    """Deviation of the Wannier bands from the DFT bands, band by band in energy order, where
    the DFT band is below ``froz_max_ev`` (all of them for None). Raises ValueError for another
    number of k-points or no band in the window."""
    if wannier_ev.shape[0] != dft_ev.shape[0]:
        raise ValueError(
            f"{wannier_ev.shape[0]} interpolated and {dft_ev.shape[0]} DFT k-points differ."
        )
    n = min(wannier_ev.shape[1], dft_ev.shape[1])
    diff = wannier_ev[:, :n] - dft_ev[:, :n]
    mask = np.ones_like(diff, dtype=bool)
    if froz_max_ev is not None:
        mask = dft_ev[:, :n] <= froz_max_ev
    if not mask.any():
        raise ValueError("no DFT band lies inside the frozen window.")
    values = diff[mask]
    bands = int(mask.any(axis=0).sum())
    return BandDeviation(
        float(np.max(np.abs(values))), float(np.sqrt(np.mean(values**2))), bands, froz_max_ev
    )


def load_wannier(workdir: str | Path, step: str | None = None) -> WannierData:
    """The ``w90`` step of the workflow in ``workdir``. Raises WorkflowError without one."""
    from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, attach_workflow
    from pwgui.core.workflow.analysis import StepAnalysisError, load_step_results, step_xml

    workdir = Path(workdir)
    try:
        workflow = Workflow.from_dict(json.loads((workdir / WORKFLOW_FILE).read_text()))
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{workdir}: no workflow can be read ({exc}).") from None
    found = [s for s in workflow.steps if s.kind == "w90" and step in (None, s.name)]
    if not found:
        raise WorkflowError(f"{workflow.name}: no Wannier90 step.")
    w90 = found[0]
    job = attach_workflow(workdir)
    states = job.step_states() if job is not None else {}
    state = states.get(w90.name, "pending")
    stepdir = workdir / STEPS_DIR / w90.name
    structure = workflow.root.structure
    try:
        arrays = load_step_results(stepdir)
    except StepAnalysisError as exc:
        error = str(exc) if state == "done" else f"The Wannier90 step has not finished ({state})."
        return WannierData(workflow.name, w90.name, state, structure, None, {}, error=error)
    summary = _summary(arrays)
    dft: NDArray[np.float64] | None = None
    deviation: BandDeviation | None = None
    problem = ""
    compare = next((s for s in workflow.steps if s.options.get("wannier_compare")), None)
    if compare is not None and "band_energies_ev" in arrays:
        try:
            xml = step_xml(workdir / STEPS_DIR / compare.name)
            bands = read_bands(xml)
            dft = np.asarray(bands.energies_ev, dtype=float)
            if dft.ndim == 3:  # (n_spin, n_k, n_bands): unpolarized only
                dft = dft[0]
            deviation = band_deviation(
                np.asarray(arrays["band_energies_ev"], dtype=float), dft, _froz_max(stepdir)
            )
        except (PwguiError, OSError, ValueError) as exc:
            problem = f"No comparison with the DFT bands: {exc}"
    return WannierData(
        workflow.name, w90.name, state, structure, arrays, summary, dft, deviation, problem
    )


def _summary(arrays: dict[str, Any]) -> dict[str, Any]:
    spreads = np.asarray(arrays.get("spreads", []), dtype=float)
    return {
        "n_wann": len(spreads),
        "total_spread": float(spreads.sum()) if len(spreads) else 0.0,
        "max_spread": float(spreads.max()) if len(spreads) else 0.0,
        "omega": dict(arrays.get("omega", {})),
        "iterations": int(arrays["iterations"][-1]) if len(arrays.get("iterations", [])) else 0,
    }


def _froz_max(stepdir: Path) -> float | None:
    """``dis_froz_max`` of the step's ``.win`` file (None: no disentanglement, all bands)."""
    from pwgui.core.qe.post import WANNIER_SEEDNAME

    try:
        text = (stepdir / f"{WANNIER_SEEDNAME}.win").read_text()
    except OSError:
        return None
    m = re.search(r"^\s*dis_froz_max\s*=\s*(\S+)", text, re.MULTILINE)
    return float(m.group(1)) if m else None


__all__ = ["BandDeviation", "WannierData", "band_deviation", "load_wannier"]
