# SPDX-License-Identifier: GPL-3.0-or-later
"""What a finished workflow step computed (M2 decision D2).

:func:`analyze_step` reads a step's files once and returns a small summary (the gap, the Fermi
energy, Löwdin charges, the work function, …) that projects keep in the step's results JSON.
The arrays behind it (eigenvalues along the path, DOS and PDOS curves, planar averages) go into
``steps/<name>/results.json.gz`` (:data:`RESULTS_FILE`), which viewers read with
:func:`load_step_results`. Volumetric data stays in pp.x's cube file, named in the summary.

File I/O: call it off the GUI thread (``check_workflow`` does).
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pwgui.core.qe import bse, epw, gw, neb, optics, phonon, supercond, vibrations
from pwgui.core.qe.bader import ACF, ELECTRON_TOLERANCE, read_acf
from pwgui.core.qe.bader import summary as bader_summary
from pwgui.core.qe.electronic import Drop, band_edges, read_bands, work_function
from pwgui.core.qe.hp import read_hubbard_parameters
from pwgui.core.qe.kpath import KPath
from pwgui.core.qe.post import WANNIER_SEEDNAME
from pwgui.core.qe.post_out import cube_quantity, read_cube, read_dos, read_pdos, read_projwfc_out
from pwgui.core.qe.pw_input import DEFAULT_PREFIX
from pwgui.core.qe.results import read_pw_xml
from pwgui.core.qe.tddfpt import read_spectrum
from pwgui.core.qe.transport import read_transport
from pwgui.core.qe.wannier import WannierError, read_band_dat, read_wout
from pwgui.core.structure.model import element_of_kind
from pwgui.core.workflow.model import Step
from pwgui.core.workflow.render import KPATH_FILE
from pwgui.errors import PwguiError
from pwgui.units import HA_EV

RESULTS_FILE = "results.json.gz"
RESULTS_FORMAT = 1
#: data-file-schema.xml of a pw.x step, relative to its directory (outdir ./out, prefix pwgui)
_XML = Path("out") / "pwgui.save" / "data-file-schema.xml"


class StepAnalysisError(PwguiError):
    """A step's outputs cannot be analyzed."""


def step_xml(stepdir: Path, entry: Mapping[str, Any] | None = None) -> Path:
    """A pw.x step's XML: from its job entry, else the default location."""
    xml = (entry or {}).get("xml")
    return stepdir / str(xml) if xml else stepdir / _XML


def read_fermi(xml: Path) -> float | None:
    """The Fermi energy (or the highest occupied level) in eV from a pw.x XML."""
    try:
        band = ET.parse(xml).getroot().find("output/band_structure")
    except (OSError, ET.ParseError) as exc:
        raise StepAnalysisError(f"{xml}: cannot read the pw.x XML ({exc}).") from None
    if band is None:
        return None
    text = band.findtext("fermi_energy") or band.findtext("highestOccupiedLevel")
    return float(text) * HA_EV if text else None


def read_drop(xml: Path) -> Drop | None:
    """The dipole correction's sawtooth drop that a pw.x run used (its XML's input
    ``electric_field``), or None without a dipole correction."""
    try:
        field = ET.parse(xml).getroot().find("input/electric_field")
    except (OSError, ET.ParseError) as exc:
        raise StepAnalysisError(f"{xml}: cannot read the pw.x XML ({exc}).") from None
    if field is None or (field.findtext("dipole_correction") or "").strip() != "true":
        return None
    try:
        return Drop(
            int(field.findtext("electric_field_direction") or "") - 1,
            float(field.findtext("potential_max_position") or ""),
            float(field.findtext("potential_decrease_width") or ""),
        )
    except ValueError:
        raise StepAnalysisError(
            f"{xml}: the dipole correction's settings (electric_field) are incomplete."
        ) from None


def _tolist(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_step_results(stepdir: Path, kind: str, arrays: Mapping[str, Any]) -> Path:
    """Write ``results.json.gz`` (reproducible: no time stamp in the gzip header)."""
    data = {"format": RESULTS_FORMAT, "kind": kind, **{k: _tolist(v) for k, v in arrays.items()}}
    path = stepdir / RESULTS_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))
    tmp.replace(path)
    return path


def load_step_results(stepdir: str | Path) -> dict[str, Any]:
    """The arrays a step's analysis wrote (lists; ``kind`` says which)."""
    path = Path(stepdir) / RESULTS_FILE
    try:
        data: dict[str, Any] = json.loads(gzip.decompress(path.read_bytes()))
    except FileNotFoundError:
        raise StepAnalysisError(f"{path}: no results (the step has not been analyzed).") from None
    except (OSError, ValueError) as exc:
        raise StepAnalysisError(f"{path}: unreadable ({exc}).") from None
    if data.get("format") != RESULTS_FORMAT:
        raise StepAnalysisError(
            f"{path}: results format {data.get('format')!r}, expected {RESULTS_FORMAT}."
        )
    return data


def analyze_step(
    steps: Path,
    step: Step,
    kinds: Sequence[str],
    entries: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Analyze the finished ``step``, whose files are in ``steps/<step.name>``: write its
    ``results.json.gz`` and return its summary (None for steps with nothing to analyze: the
    root, scf and nscf runs, which are read as SCF results or only feed other steps).

    ``kinds`` are the structure's species labels per atom; ``entries`` the steps' job entries
    (for their XML paths). Raises StepAnalysisError (or another PwguiError from a parser) when
    the outputs are missing or malformed."""
    steps = Path(steps)
    stepdir = steps / step.name
    entries = entries or {}
    if step.kind == "bands":
        return _bands(stepdir, entries.get(step.name))
    if step.kind == "dos":
        return _dos(stepdir)
    if step.kind == "projwfc" and step.options.get("wannier"):
        return None  # only feeds the SCDM fit
    if step.kind == "projwfc":
        return _pdos(stepdir, step, kinds, steps, entries)
    if step.kind == "pp":
        return _pp(stepdir, step, steps, entries)
    if step.kind == "hp":
        return _hp(stepdir)
    if step.kind == "w90":
        return _wannier(stepdir)
    if step.kind == "eps":
        return _optics(stepdir, step)
    if step.kind == "tds":
        return _tddfpt(stepdir, step)
    if step.kind == "bader":
        return _bader(stepdir, step, kinds)
    if step.kind == "btp2t":
        return _transport(stepdir, step, steps, entries)
    if step.kind == "gw":
        return _gw(stepdir, step, steps, entries)
    if step.kind == "bse":
        return _bse(stepdir)
    if step.kind == "excitons":
        return _excitons(stepdir)
    if step.kind == "mob":
        return _mobility(stepdir, step)
    if step.kind == "a2f":
        return _a2f(stepdir, step)
    if step.kind == "eliashberg":
        return _eliashberg(stepdir, step)
    if step.kind == "matdyn" and step.options.get("dos"):
        return _phonon_dos(stepdir, kinds)
    if step.kind == "matdyn":
        return _phonon_bands(stepdir, steps / str(step.parent), kinds)
    if step.kind == "neb":
        return _neb(stepdir)
    if step.kind == "ph" and step.options.get("vibrations"):
        return _vibrations(stepdir)
    return None


def _single(directory: Path, pattern: str, program: str) -> Path:
    found = sorted(directory.glob(pattern))
    if not found:
        raise StepAnalysisError(f"{directory}: no {pattern} file. Did {program} finish?")
    return found[0]


def _phonon_bands(stepdir: Path, q2r_dir: Path, kinds: Sequence[str]) -> dict[str, Any]:
    path = KPath.from_dict(json.loads((stepdir / KPATH_FILE).read_text()))
    points = phonon.dispersion_points(path)
    frequencies = phonon.read_frequencies(_single(stepdir, "*.modes", "matdyn.x"))
    if len(frequencies) != len(points.q):
        raise StepAnalysisError(
            f"{stepdir}: {len(frequencies)} q-points in the output, {len(points.q)} in the path."
        )
    dielectric = phonon.read_dielectric(_single(q2r_dir, "*.fc", "q2r.x"))
    keep = points.keep
    frequencies = frequencies[keep]
    low, high = float(np.min(frequencies)), float(np.max(frequencies))
    lowest = int(np.argmin(np.min(frequencies, axis=1)))
    summary: dict[str, Any] = {
        "kind": "phonons",
        "min_cm1": low,
        "max_cm1": high,
        "min_q": [float(x) for x in points.q[keep][lowest]],
        "imaginary": low < phonon.IMAGINARY_CM1,
        "polar": dielectric is not None,
    }
    write_step_results(
        stepdir,
        "phonons",
        {
            "frequencies_cm1": frequencies,
            "q": points.q[keep],
            "distances": points.distances[keep],
            "segments": points.segments[keep],
            "ticks": [list(t) for t in path.ticks()],
            "kinds": list(kinds),
            "epsilon": None if dielectric is None else dielectric.epsilon,
            "born": None if dielectric is None else dielectric.born,
        },
    )
    return summary


def _neb(stepdir: Path) -> dict[str, Any]:
    path = _single(stepdir, "*.path", "neb.x")
    band = neb.read_band(stepdir, path.stem)
    return {
        "kind": "neb",
        "forward_ev": band.forward_ev,
        "backward_ev": band.backward_ev,
        "reaction_ev": band.reaction_ev,
        "saddle": band.saddle,
        "steps": band.steps,
    }


def _vibrations(stepdir: Path) -> dict[str, Any]:
    modes = vibrations.molecular_modes(
        vibrations.read_gamma_matrix(_single(stepdir, "*.dyn", "ph.x"))
    )
    write_step_results(
        stepdir,
        "vibrations",
        {
            "frequencies_cm1": modes.frequencies_cm1,
            "displacements": modes.displacements,
            "infrared_km_mol": modes.infrared,
            "rigid_cm1": modes.rigid_cm1,
        },
    )
    return {
        "kind": "vibrations",
        "min_cm1": float(modes.frequencies_cm1[0]),
        "max_cm1": float(modes.frequencies_cm1[-1]),
        "imaginary": modes.imaginary,
        "zero_point_ev": modes.zero_point_ev,
        "rigid_cm1": float(np.max(np.abs(modes.rigid_cm1))),
    }


def _phonon_dos(stepdir: Path, kinds: Sequence[str]) -> dict[str, Any]:
    dos = phonon.read_phonon_dos(_single(stepdir, "*.phdos", "matdyn.x"))
    write_step_results(
        stepdir,
        "phonon_dos",
        {
            "frequencies_cm1": dos.frequencies,
            "total": dos.total,
            "partial": dos.partial,
            "kinds": list(kinds),
        },
    )
    summary: dict[str, Any] = {
        "kind": "phonon_dos",
        "imaginary_weight": phonon.imaginary_weight(dos),
    }
    try:
        summary["zero_point_ev"] = phonon.thermodynamics(dos, [0.0]).zero_point
    except phonon.PhononError as exc:  # unstable: the document says so
        summary["note"] = str(exc)
    return summary


def _bands(stepdir: Path, entry: Mapping[str, Any] | None) -> dict[str, Any]:
    path = None
    if (stepdir / KPATH_FILE).is_file():
        path = KPath.from_dict(json.loads((stepdir / KPATH_FILE).read_text()))
    bands = read_bands(step_xml(stepdir, entry), path)
    edges = band_edges(bands)
    write_step_results(
        stepdir,
        "bands",
        {
            "energies_ev": bands.energies_ev,
            "distances": bands.distances,
            "kpoints": bands.kpoints,
            "ticks": [list(t) for t in bands.ticks],
            "fermi_ev": bands.fermi_ev,
            # what the band edges need (core.workflow.electronic_data recomputes them)
            "nelec": bands.nelec,
            "noncollinear": bands.noncollinear,
        },
    )
    summary: dict[str, Any] = {
        "kind": "bands",
        "nspin": bands.nspin,
        "nk": bands.nk,
        "nbands": bands.nbands,
        "fermi_ev": bands.fermi_ev,
        "metal": edges.metal,
        "gap_ev": edges.gap_ev,
    }
    if not edges.metal:
        summary.update(
            vbm_ev=edges.vbm_ev,
            cbm_ev=edges.cbm_ev,
            direct=edges.direct,
            direct_gap_ev=edges.direct_gap_ev,
            vbm_label=bands.label_at(edges.vbm_k) if edges.vbm_k is not None else None,
            cbm_label=bands.label_at(edges.cbm_k) if edges.cbm_k is not None else None,
        )
    return summary


def _wannier(stepdir: Path) -> dict[str, Any]:
    result = read_wout(stepdir / f"{WANNIER_SEEDNAME}.wout")
    arrays: dict[str, Any] = {
        "centres": result.centres,
        "spreads": result.spreads,
        "iterations": result.iterations,
        "omega_history": result.omega_history,
        "gradient_history": result.gradient_history,
        "omega": dict(result.omega),
    }
    try:
        distance, energies, labels = read_band_dat(stepdir)
        arrays.update(
            band_distances=distance, band_energies_ev=energies, band_ticks=[list(t) for t in labels]
        )
    except WannierError:
        pass  # no band path (bands_plot is off for a structure without one)
    write_step_results(stepdir, "wannier", arrays)
    return {
        "kind": "wannier",
        "n_wann": len(result.spreads),
        "total_spread": result.total_spread,
        "max_spread": float(np.max(result.spreads)),
        "omega": dict(result.omega),
        "iterations": int(result.iterations[-1]) if len(result.iterations) else 0,
        "converged": result.converged,
        "bands": "band_energies_ev" in arrays,
    }


def _optics(stepdir: Path, step: Step) -> dict[str, Any]:
    def text(path: Path) -> str:
        return path.read_text(errors="replace") if path.is_file() else ""

    names = {"prefix": DEFAULT_PREFIX, "outdir": ""}
    for line in text(stepdir / step.input_name).splitlines():
        key, _, value = line.partition("=")
        if key.strip() in names:
            names[key.strip()] = value.strip().strip("'")
    result = optics.read_epsilon(stepdir, names["prefix"])
    nscf_input = text((stepdir / names["outdir"]).parent / "pw.in")
    note = ""
    if optics.needs_correction(text(stepdir / step.output_name), nscf_input):
        result, note = optics.corrected(result), optics.CORRECTION_NOTE
    write_step_results(
        stepdir,
        "optics",
        {
            "energies_ev": result.energies_ev,
            "eps1": result.eps1,
            "eps2": result.eps2,
            "loss": result.loss,
            "ieps": result.ieps,
            "note": note,
        },
    )
    peaks = [result.peak(axis) for axis in range(3)]
    return {
        "kind": "optics",
        "static": [float(x) for x in result.static],
        "peak_ev": [p[0] for p in peaks],
        "peak_eps2": [p[1] for p in peaks],
        "wmax_ev": float(result.energies_ev[-1]),
        **({"note": note} if note else {}),
    }


def _bse(stepdir: Path) -> dict[str, Any]:
    found = bse.read_spectrum(stepdir)
    write_step_results(
        stepdir,
        "bse",
        {
            "quantity": found.quantity,
            "energies_ev": found.energies_ev,
            "imaginary": found.imaginary,
            "real": found.real,
            "imaginary_ip": found.imaginary_ip,
            "real_ip": found.real_ip,
        },
    )
    peak = int(np.argmax(found.imaginary))
    return {
        "kind": "bse",
        "quantity": found.quantity,
        "peak_ev": float(found.energies_ev[peak]),
        "static": float(found.real[0]),
    }


def _mobility(stepdir: Path, step: Step) -> dict[str, Any]:
    found = epw.read_mobility(
        stepdir / step.output_name,
        str(step.options.get("mobility_hall") or ""),
        bool(step.options.get("slab", False)),
    )
    write_step_results(
        stepdir,
        "mobility",
        {
            "carrier": found.carrier,
            "temperatures": found.temperatures,
            "fermi_ev": found.fermi_ev,
            "concentration_cm3": found.concentration_cm3,
            "bte": found.bte,
            "serta": found.serta,
            "iterations": found.iterations,
            "converged": found.converged,
            "slab": found.slab,
            "hall_axis": found.hall_axis,
            **({"hall_factor": found.hall_factor} if found.hall_factor is not None else {}),
        },
    )
    return {
        "kind": "mobility",
        "carrier": found.carrier,
        "temperatures": [float(t) for t in found.temperatures],
        "mobility": [float(m) for m in found.average],
        "converged": found.converged,
    }


def _a2f(stepdir: Path, step: Step) -> dict[str, Any]:
    found = supercond.read_a2f(_single(stepdir, "*.a2f", "epw.x"))
    fermi, dos = supercond.read_fermi_level(stepdir / step.output_name)
    write_step_results(
        stepdir,
        "a2f",
        {
            "energies_mev": found.energies_mev,
            "a2f": found.a2f,
            "cumulative": found.cumulative,
            "summed_lambda": found.summed_lambda,
            "electron_smearing_ev": found.electron_smearing_ev,
            "fermi_ev": fermi,
            "dos": dos,
        },
    )
    muc = float(step.options.get("supercond_muc", 0.1))
    estimate = supercond.tc_estimates(found, muc)
    return {
        "kind": "a2f",
        "lambda": found.coupling,
        "omega_log_mev": estimate.omega_log_mev,
        "muc": muc,
        "tc_k": estimate.allen_dynes,
    }


def _eliashberg(stepdir: Path, step: Step) -> dict[str, Any]:
    path = stepdir / step.output_name
    if step.options.get("solve") == "tc":
        found = supercond.read_eigenvalues(path)
        arrays = {"temperatures": found.temperatures, "eigenvalues": found.values}
        write_step_results(stepdir, "eliashberg_tc", arrays)
        return {"kind": "eliashberg_tc", "tc_k": found.tc}
    gaps = supercond.read_gaps(path)
    files = supercond.distribution_files(stepdir)
    distributions: list[tuple[float, list[float], list[float]]] = []
    for gap in gaps:
        near = min(files, key=lambda t: abs(t - gap.temperature), default=None)
        if near is not None and abs(near - gap.temperature) < 0.006:  # two decimals in the name
            x, y = supercond.read_distribution(files[near])
            distributions.append((gap.temperature, x.tolist(), y.tolist()))
    mode = str(step.options.get("supercond_gap", "isotropic"))
    write_step_results(
        stepdir,
        "gap",
        {
            "mode": mode,
            "gaps": [dataclasses.asdict(g) for g in gaps],
            "distributions": distributions,
        },
    )
    first = gaps[0]
    return {
        "kind": "gap",
        "mode": mode,
        "temperature": first.temperature,
        "lowest_mev": first.lowest,
        "highest_mev": first.highest,
        "converged": first.converged,
    }


def _excitons(stepdir: Path) -> dict[str, Any]:
    found = bse.read_excitons(stepdir)
    write_step_results(
        stepdir, "excitons", {"energies_ev": found.energies_ev, "strengths": found.strengths}
    )
    return {
        "kind": "excitons",
        "lowest_ev": found.lowest,
        "lowest_bright_ev": found.lowest_bright,
        "count": len(found.energies_ev),
    }


def _tddfpt(stepdir: Path, step: Step) -> dict[str, Any]:
    mode = str(step.options.get("mode", "molecule"))
    prefix = DEFAULT_PREFIX
    path = stepdir / step.input_name
    for line in (path.read_text() if path.is_file() else "").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "prefix":
            prefix = value.strip().strip("'")
    result = read_spectrum(stepdir, mode, prefix)
    arrays: dict[str, Any] = {
        "energies_ev": result.energies_ev,
        "chi_re": result.chi_re,
        "chi_im": result.chi_im,
    }
    for name in ("strength", "eps1", "eps2", "loss"):
        if (values := getattr(result, name)) is not None:
            arrays[name] = values
    write_step_results(stepdir, "tddfpt", arrays)
    energy, height = result.peak()
    summary: dict[str, Any] = {"kind": "tddfpt", "mode": mode, "peak_ev": energy, "peak": height}
    if mode == "eels" and result.eps1 is not None:
        summary["static_eps"] = float(result.eps1[0])
    elif (alpha := result.static_polarizability) is not None:
        summary["static_polarizability"] = alpha
    return summary


def _bader(stepdir: Path, step: Step, kinds: Sequence[str]) -> dict[str, Any]:
    result = read_acf(stepdir / ACF)
    valence = [float(z) for z in step.options.get("valence", [])]
    labels = list(kinds) or [""] * len(result.charge)
    data = bader_summary(result, valence, labels)
    write_step_results(stepdir, "bader", {**data, "positions": result.positions})
    error = result.electron_error(valence, float(step.options.get("tot_charge", 0.0)))
    return {
        "kind": "bader",
        "net": data["net"],
        "kinds": labels,
        "electron_error": error,
        "coarse": abs(error) > ELECTRON_TOLERANCE,
    }


def _gw(
    stepdir: Path, step: Step, steps: Path, entries: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Quasiparticle energies on the nscf run's irreducible points, and the gaps there."""
    name = "gwnscf"
    xml = step_xml(steps / name, entries.get(name))
    bands = read_bands(xml)
    structure = read_pw_xml(xml).structure
    # Cartesian Å⁻¹ with 2π → crystal coordinates
    kpoints = bands.kpoints @ np.asarray(structure.cell, float).T / (2 * np.pi)
    mesh = gw.read_mesh(xml)
    table = gw.read_qp(stepdir)
    qp = gw.arrange_spins(table, kpoints, bands, mesh)
    dft, corrected = qp.dft_gap(), qp.qp_gap()
    summary: dict[str, Any] = {
        "kind": "gw",
        "gap_ev": corrected.gap_ev,
        "direct_gap_ev": corrected.direct_ev,
        "dft_gap_ev": dft.gap_ev,
        "dft_direct_gap_ev": dft.direct_ev,
    }
    if step.options.get("check"):
        summary["check"] = step.options["check"]

    def arrays(part: gw.QpEnergies) -> dict[str, Any]:
        return {
            "dft_ev": part.dft_ev,
            "correction_ev": part.correction_ev,
            "z": np.where(np.isfinite(part.z), part.z, -1.0),
            "occupied": part.occupied,
        }

    data = {
        "kpoints": qp.kpoints,
        "bands": qp.bands,
        **arrays(qp),
        "mesh": list(mesh),
        "block_size": table.block_size,
    }
    if qp.down is not None:
        data.update({f"{name}_down": value for name, value in arrays(qp.down).items()})
    write_step_results(stepdir, "gw", data)
    return summary


def _transport(
    stepdir: Path, step: Step, steps: Path, entries: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    result = read_transport(stepdir)
    fermi = None
    dft = step.options.get("dft_step")
    if dft:
        xml = step_xml(steps / str(dft), entries.get(str(dft)))
        fermi = read_fermi(xml) if xml.is_file() else None
    if fermi is None:
        raise StepAnalysisError("The nscf run's XML has no Fermi energy: cannot reference μ.")
    mu = result.mu_ev(fermi)
    write_step_results(
        stepdir,
        "transport",
        {
            "temperatures": result.temperatures,
            "mu_ev": mu,
            "n": result.n,
            "sigma": result.sigma,
            "seebeck": result.seebeck,
            "kappa": result.kappa,
            "fermi_ev": fermi,
        },
    )
    at_neutral = []
    for t, temperature in enumerate(result.temperatures):
        i = result.neutral_index(t)
        at_neutral.append(
            {
                "temperature": float(temperature),
                "mu_ev": float(mu[i]),
                "seebeck_uv_k": float(result.seebeck[t, i].mean() * 1e6),
                "sigma_tau": float(result.sigma[t, i].mean()),
                "kappa_tau": float(result.kappa[t, i].mean()),
            }
        )
    return {"kind": "transport", "neutral": at_neutral}


def _one(stepdir: Path, pattern: str, what: str) -> Path:
    found = sorted(stepdir.glob(pattern))
    if len(found) != 1:
        raise StepAnalysisError(
            f"{stepdir}: {'no' if not found else 'more than one'} {what} ({pattern})."
        )
    return found[0]


def _dos(stepdir: Path) -> dict[str, Any]:
    dos = read_dos(_one(stepdir, "*.dos", "dos.x file"))
    write_step_results(
        stepdir,
        "dos",
        {
            "energies_ev": dos.energies_ev,
            "dos": dos.dos,
            "integrated": dos.integrated,
            "fermi_ev": dos.fermi_ev,
        },
    )
    at_fermi = None
    if dos.fermi_ev is not None and dos.energies_ev[0] <= dos.fermi_ev <= dos.energies_ev[-1]:
        at_fermi = [float(np.interp(dos.fermi_ev, dos.energies_ev, d)) for d in dos.dos]
    return {"kind": "dos", "nspin": dos.nspin, "fermi_ev": dos.fermi_ev, "dos_at_fermi": at_fermi}


def _hp(stepdir: Path) -> dict[str, Any]:
    result = read_hubbard_parameters(stepdir)
    write_step_results(stepdir, "hubbard", {"sites": result.to_json()})
    manifolds = {s.kind: s.manifold for s in result.sites}
    return {
        "kind": "hubbard",
        "u": [[kind, manifolds[kind], u] for kind, u in result.u_by_kind().items()],
        "split": result.split_kinds(),
    }


def _pdos(
    stepdir: Path,
    step: Step,
    kinds: Sequence[str],
    steps: Path,
    entries: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    elements = {k: element_of_kind(k) or k for k in set(kinds)}
    pdos = read_pdos(stepdir, prefix=None, elements=elements)
    out = read_projwfc_out(stepdir / step.output_name)
    fermi = None
    if step.parent is not None:  # the nscf run the projections come from
        xml = step_xml(steps / step.parent, entries.get(step.parent))
        fermi = read_fermi(xml) if xml.is_file() else None
    charges = [
        {
            "atom": c.atom,
            "element": elements.get(kinds[c.atom - 1], "") if c.atom <= len(kinds) else "",
            "total": c.total,
            "by_l": dict(c.by_l),
            "polarization": None if c.polarization is None else c.polarization["total"],
        }
        for c in out.charges
    ]
    write_step_results(
        stepdir,
        "pdos",
        {
            "energies_ev": pdos.energies_ev,
            "dos": pdos.dos,
            "pdos": pdos.pdos,
            "fermi_ev": fermi,
            "channels": [
                {
                    "atom": c.atom,
                    "kind": c.kind,
                    "element": c.element,
                    "wfc": c.wfc,
                    "l": c.l,
                    "j": c.j,
                    "ldos": c.ldos.tolist(),
                }
                for c in pdos.channels
            ],
            "charges": charges,
        },
    )
    return {
        "kind": "pdos",
        "nspin": pdos.nspin,
        "fermi_ev": fermi,
        "spilling": out.spilling,
        "charges": charges,
    }


def _pp(
    stepdir: Path, step: Step, steps: Path, entries: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    plot_num = step.options.get("plot_num")
    quantity = cube_quantity(int(plot_num) if plot_num is not None else None)
    cube = _one(stepdir, "*.cube", "pp.x cube file")
    volume = read_cube(cube, quantity)
    summary: dict[str, Any] = {
        "kind": "volume",
        "quantity": quantity,
        "file": cube.name,
        "grid": list(volume.shape),
        "unit": volume.unit,
    }
    if quantity in ("density", "spin_density"):
        summary["integral"] = volume.integral()  # electrons, or μB for the spin density
    if not step.options.get("work_function"):
        return summary
    if step.parent is None:
        raise StepAnalysisError(f"Step {step.name!r} has no SCF to take the Fermi energy from.")
    scf_xml = step_xml(steps / step.parent, entries.get(step.parent))
    fermi = read_fermi(scf_xml)
    if fermi is None:
        raise StepAnalysisError(f"The SCF step {step.parent!r} wrote no Fermi energy.")
    axis = step.options.get("axis")
    wf = work_function(volume, fermi, None if axis is None else int(axis), drop=read_drop(scf_xml))
    sides = {
        side.name: {
            "work_function_ev": side.work_function_ev,
            "vacuum_level_ev": side.vacuum_level_ev,
            "spread_ev": side.spread_ev,
            "region": list(side.region),
        }
        for side in wf.sides
    }
    write_step_results(
        stepdir,
        "work_function",
        {
            "z": wf.z,
            "planar": wf.planar,
            "macroscopic": wf.macroscopic,
            "period_ang": wf.period_ang,
            "vacuum_region": list(wf.vacuum_region),
            "vacuum_level_ev": wf.vacuum_level_ev,
            "fermi_ev": wf.fermi_ev,
            "axis": wf.axis,
            "sides": sides,
            "drop_region": None if wf.drop_region is None else list(wf.drop_region),
        },
    )
    summary.update(
        kind="work_function",
        work_function_ev=wf.work_function_ev,
        vacuum_level_ev=wf.vacuum_level_ev,
        spread_ev=wf.spread_ev,
        fermi_ev=wf.fermi_ev,
        axis=wf.axis,
        period_ang=wf.period_ang,
    )
    if sides:
        summary["sides"] = {
            name: {k: v for k, v in side.items() if k != "region"} for name, side in sides.items()
        }
    return summary


def analysis_summary(analysis: Mapping[str, Any] | None) -> str:
    """One line for a step's analysis (the jobs panel, the monitor's steps table): the gap,
    the DOS at E_F, the work function, …; empty when there is nothing to say."""
    if not analysis:
        return ""
    kind = analysis.get("kind")
    if kind == "bands":
        if analysis.get("metal"):
            return "no gap: bands cross the Fermi energy"
        gap = analysis.get("gap_ev")
        if gap is None:
            return ""
        return f"gap {gap:.3f} eV ({'direct' if analysis.get('direct') else 'indirect'})"
    if kind == "dos":
        at = analysis.get("dos_at_fermi")
        return "DOS(E_F) " + " / ".join(f"{v:.3f}" for v in at) + " states/eV" if at else ""
    if kind == "pdos":
        spilling = analysis.get("spilling")
        return f"spilling {spilling:.4f}" if spilling is not None else ""
    if kind == "hubbard":
        return "U " + ", ".join(
            f"{k}-{m} {u:.2f} eV" if m else f"{k} {u:.2f} eV" for k, m, u in analysis.get("u", [])
        )
    if kind == "work_function":
        sides = analysis.get("sides") or {}
        if sides:
            return "work function " + ", ".join(
                f"{side['work_function_ev']:.3f} eV ({name})" for name, side in sides.items()
            )
        wf = analysis.get("work_function_ev")
        return f"work function {wf:.3f} eV" if wf is not None else ""
    if kind == "bse":
        return f"Absorption with excitons, strongest at {analysis['peak_ev']:.2f} eV"
    if kind == "mobility":
        name = "Hole" if analysis["carrier"] == "holes" else "Electron"
        text = f"{name} mobility {analysis['mobility'][0]:.4g} cm²/Vs"
        text += f" at {analysis['temperatures'][0]:g} K"
        return text if analysis["converged"] else f"{text} (not converged)"
    if kind == "a2f":
        text = f"λ = {analysis['lambda']:.2f}, "
        if not analysis["tc_k"]:
            return text + f"no superconductivity with μ* = {analysis['muc']:g}"
        return text + f"Tc about {analysis['tc_k']:.3g} K (Allen–Dynes, μ* = {analysis['muc']:g})"
    if kind == "eliashberg_tc":
        tc = analysis["tc_k"]
        return f"Tc {tc:.3g} K (isotropic)" if tc else "Tc outside the temperatures tried"
    if kind == "gap":
        low, high = analysis["lowest_mev"], analysis["highest_mev"]
        gap = f"{low:.3g}" if high - low < 1e-6 else f"{low:.3g} to {high:.3g}"
        text = f"Gap {gap} meV at {analysis['temperature']:g} K"
        return text if analysis["converged"] else f"{text} (not converged)"
    if kind == "excitons":
        text = f"Lowest exciton {analysis['lowest_ev']:.2f} eV"
        if analysis.get("lowest_bright_ev") is not None:
            text += f", lowest bright one {analysis['lowest_bright_ev']:.2f} eV"
        return text
    if kind == "gw":
        return (
            f"GW gap {analysis['gap_ev']:.2f} eV (DFT {analysis['dft_gap_ev']:.2f}), direct "
            f"{analysis['direct_gap_ev']:.2f} eV (DFT {analysis['dft_direct_gap_ev']:.2f})"
        )
    if kind == "transport":
        first = analysis["neutral"][0]
        return (
            f"S = {first['seebeck_uv_k']:+.1f} µV/K and σ/τ = {first['sigma_tau']:.2e} at "
            f"neutrality, {first['temperature']:g} K"
        )
    if kind == "phonons":
        if analysis.get("imaginary"):
            return f"unstable: imaginary modes down to {analysis['min_cm1']:.0f} cm⁻¹"
        return f"phonons up to {analysis['max_cm1']:.0f} cm⁻¹, none imaginary"
    if kind == "neb":
        if analysis.get("saddle") is None:
            return f"no barrier: an end is the highest (ΔE {analysis['reaction_ev']:+.3f} eV)"
        return (
            f"barrier {analysis['forward_ev']:.3f} eV forward, {analysis['backward_ev']:.3f} eV "
            "backward"
        )
    if kind == "vibrations":
        if analysis.get("imaginary"):
            return f"not a minimum: imaginary modes down to {analysis['min_cm1']:.0f} cm⁻¹"
        return (
            f"vibrations from {analysis['min_cm1']:.0f} to {analysis['max_cm1']:.0f} cm⁻¹, "
            f"zero-point energy {1000 * analysis['zero_point_ev']:.1f} meV"
        )
    if kind == "phonon_dos":
        zero_point = analysis.get("zero_point_ev")
        if zero_point is None:
            return "imaginary modes: no harmonic free energy"
        return f"zero-point energy {1000 * zero_point:.1f} meV"
    if kind == "bader":
        by_kind: dict[str, list[float]] = {}
        for label, q in zip(analysis["kinds"], analysis["net"], strict=True):
            by_kind.setdefault(label, []).append(q)
        text = ", ".join(f"{k} {sum(v) / len(v):+.2f}" for k, v in by_kind.items())
        return text + (" (grid too coarse)" if analysis.get("coarse") else "")
    if kind == "tddfpt":
        what = "loss peak" if analysis.get("mode") == "eels" else "strongest absorption"
        return f"{what} at {analysis['peak_ev']:.2f} eV"
    if kind == "optics":
        static = analysis.get("static") or []
        if not static:
            return ""
        mean = sum(static) / len(static)
        return f"ε₁(0) = {mean:.2f}, ε₂ peak at {analysis['peak_ev'][0]:.2f} eV"
    if kind == "wannier":
        spread = analysis.get("total_spread")
        if spread is None:
            return ""
        done = "" if analysis.get("converged") else ", not converged"
        return f"{analysis.get('n_wann')} Wannier functions, spread {spread:.2f} Å²{done}"
    if kind == "volume":
        quantity = str(analysis.get("quantity", "")).replace("_", " ")
        integral = analysis.get("integral")
        if integral is None:
            return f"{quantity} cube"
        unit = "e" if analysis.get("quantity") == "density" else "μB"
        return f"{quantity} cube, {integral:.3f} {unit} in the cell"
    return ""


__all__ = [
    "RESULTS_FILE",
    "RESULTS_FORMAT",
    "StepAnalysisError",
    "analysis_summary",
    "analyze_step",
    "load_step_results",
    "read_drop",
    "read_fermi",
    "step_xml",
    "write_step_results",
]
