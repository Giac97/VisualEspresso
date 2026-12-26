# SPDX-License-Identifier: GPL-3.0-or-later
"""Recipes: the steps that compute electronic properties from a root SCF or relaxation.

``plan_workflow(calc, properties)`` builds the tree. Properties that need the same intermediate
share it: DOS and PDOS read one ``nscf``, and every property reads one SCF. After a relaxation
(``relax``/``vc-relax``), an SCF on the final structure comes first:

- ``bands``: SCF → pw.x ``bands`` along the high-symmetry path;
- ``dos``, ``pdos``: SCF → ``nscf`` (denser mesh) → ``dos.x`` / ``projwfc.x``;
- ``charge_density``, ``spin_density``, ``elf``: SCF → ``pp.x`` (plot_num 0, 6, 8), a cube file;
- ``work_function``: SCF → ``pp.x`` (plot_num 11, the electrostatic potential); the planar
  average and the vacuum level are computed in core from the cube (decision D6);
- ``hubbard_u``: SCF → ``hp.x``, U of the HUBBARD card's manifolds by linear response (M5
  WP5); without a card, of the d and f manifolds. The root then lists the Hubbard atoms
  first, seeds manifolds without a U and converges tightly (core.qe.hp.hp_root).
- ``wannier``: SCF → ``wnscf`` (pw.x ``nscf`` on the full mesh, no symmetry) → ``w90pp``
  (``wannier90.x -pp``) → ``pw2wan`` (``pw2wannier90.x``) → ``w90`` (``wannier90.x``): maximally
  localized Wannier functions from SCDM projections and the interpolated bands (M5 WP7,
  core.qe.wannier);
- ``gw``: SCF → ``gwnscf`` (irreducible mesh, many empty bands) → ``p2y`` → ``yinit`` (Yambo's
  setup) → ``gw`` (``yambo``, G0W0 quasiparticle energies), and ``gwbands``, the DFT bands along
  the path that the interpolated corrections are added to (M6 WP7, core.qe.gw);
- ``bse``: the GW steps → ``bse`` (``yambo``, absorption with excitons) → ``excitons`` (``ypp``,
  their energies and strengths; M6 WP8, core.qe.bse);
- ``phonons``: SCF → ``ph.x`` on a q-mesh → ``q2r.x`` → ``matdyn.x`` twice, for the dispersion
  and the DOS (M6 WP1, core.qe.phonon). The root converges tightly (``phonon_root``).
- ``vibrations`` (molecules): SCF → ``ph.x`` at Γ (M6 WP3, core.qe.vibrations).
- ``solvation`` (molecules, slabs): SCF → ``solvvac`` and ``solvent``, both with Environ's pw.x (M6
  WP6, core.qe.environ).
"""

from __future__ import annotations

import dataclasses
import posixpath
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from pwgui.core.qe import bse, environ, epw, gw, supercond, wannier
from pwgui.core.qe.bader import bader_arguments, uses_all_electron, valence_electrons
from pwgui.core.qe.hp import default_manifolds, hp_root
from pwgui.core.qe.kpath import kpath_issues
from pwgui.core.qe.options import PROPERTIES, CalcOptions, PostOptions, Property
from pwgui.core.qe.phonon import phonon_root
from pwgui.core.qe.phonon import unsupported as phonons_unsupported
from pwgui.core.qe.pw_input import DEFAULT_OUTDIR, DEFAULT_PREFIX, PwCalculation
from pwgui.core.qe.transport import (
    dft_directory,
    integrate_arguments,
    interpolate_arguments,
    nscf_for,
)
from pwgui.core.qe.vibrations import vibration_root
from pwgui.core.workflow.model import Step, StepKind, Workflow
from pwgui.errors import WorkflowError

if TYPE_CHECKING:
    from pwgui.config import Config

#: pp.x steps: property → (step name, plot_num)
PP_PROPERTIES: Mapping[Property, tuple[str, int]] = {
    "charge_density": ("density", 0),
    "spin_density": ("spin", 6),
    "elf": ("elf", 8),
    "work_function": ("potential", 11),
}
_ROOT_CALCULATIONS = frozenset({"scf", "relax", "vc-relax"})


def plan_workflow(
    calc: PwCalculation,
    properties: Iterable[Property],
    post: PostOptions | None = None,
    name: str = "",
    work_function_axis: int | None = None,
) -> Workflow:
    """The workflow that computes ``properties`` from ``calc`` (an SCF or a relaxation).

    With no properties it is ``calc`` alone. Raises WorkflowError for an unknown property or a
    root calculation that properties cannot follow (MD, a bands or nscf run)."""
    post = post or PostOptions()
    if work_function_axis is None:
        work_function_axis = post.work_function_axis
    wanted = list(dict.fromkeys(properties))
    unknown = [p for p in wanted if p not in PROPERTIES]
    if unknown:
        raise WorkflowError(
            f"Unknown propert{'ies' if len(unknown) > 1 else 'y'} {', '.join(unknown)}: use "
            f"{', '.join(PROPERTIES)}."
        )
    # a mobility and superconductivity need the phonon steps and the coupling
    coupling: tuple[Property, ...] = ("mobility", "superconductivity")
    coupled = [p for p in coupling if p in wanted]
    if len(coupled) > 1:
        raise WorkflowError(
            "A mobility needs a semiconductor and superconductivity a metal: choose one."
        )
    wanted_phonons = "phonons" in wanted or bool(coupled)
    calculation = str(calc.get("control", "calculation", "scf"))
    root_name = "relax" if calculation in ("relax", "vc-relax") else calculation
    steps = [Step(root_name, "pw")]
    if "hubbard_u" in wanted and calculation in _ROOT_CALCULATIONS:
        calc = hp_root(calc)
    if wanted_phonons and calculation in _ROOT_CALCULATIONS:
        calc = phonon_root(calc)
    if coupled and calculation in _ROOT_CALCULATIONS:
        calc = epw.layer_root(calc)
    if "vibrations" in wanted and calculation in _ROOT_CALCULATIONS:
        calc = vibration_root(calc)
    label = name or calc.structure.label or calc.structure.formula
    if not wanted:
        return Workflow(label, calc, tuple(steps))
    if calculation not in _ROOT_CALCULATIONS:
        raise WorkflowError(
            f"Properties are computed after an SCF or a relaxation, not after "
            f"calculation='{calculation}'. Start from an SCF."
        )
    scf = "scf"
    if root_name == "relax":
        steps.append(Step("scf", "scf", "relax"))
    post_options = {f.name: getattr(post, f.name) for f in dataclasses.fields(post)}
    if "bands" in wanted:
        steps.append(
            Step("bands", "bands", scf, _pick(post_options, "nbnd", "path_density", "path"))
        )
    if "dos" in wanted or "pdos" in wanted:
        steps.append(
            Step(
                "nscf",
                "nscf",
                scf,
                _pick(post_options, "nbnd", "nscf_kspacing", "nscf_occupations"),
            )
        )
        energies = _pick(post_options, "dos_step_ev", "dos_broadening_ev")
        if "dos" in wanted:
            steps.append(Step("dos", "dos", "nscf", energies))
        if "pdos" in wanted:
            steps.append(Step("pdos", "projwfc", "nscf", energies))
    for prop in wanted:
        if prop in PP_PROPERTIES:
            step_name, plot_num = PP_PROPERTIES[prop]
            options: dict[str, Any] = {"plot_num": plot_num}
            if prop == "work_function":
                options["work_function"] = True
                if work_function_axis is not None:
                    options["axis"] = work_function_axis
            steps.append(Step(step_name, "pp", scf, options))
    if "wannier" in wanted:
        options = {"wannier": True, **_pick(post_options, "nbnd", "path_density", "path")}
        options.update(
            wannier_mode=post.wannier_mode,
            wannier_kspacing=post.wannier_kspacing,
            wannier_mu_ev=post.wannier_mu_ev,
            wannier_sigma_ev=post.wannier_sigma_ev,
            wannier_fit=post.wannier_fit,
            wannier_projections=list(post.wannier_projections),
            wannier_win=dict(post.wannier_win),
        )
        if post.wannier_num_wann is not None:
            options["wannier_num_wann"] = post.wannier_num_wann
        steps.append(Step("wnscf", "nscf", scf, options))
        if post.wannier_fit and wannier.resolved_mode(calc, post) == "erfc":
            # projectability of every band on the atomic functions: the erfc weight is fitted to
            # it (WannierSetup.fit); it runs before the Wannier90 steps need the numbers
            steps.append(Step("wproj", "projwfc", "wnscf", {"wannier": True}))
        steps.append(Step("w90pp", "w90pp", "wnscf", dict(options)))
        steps.append(Step("pw2wan", "pw2wan", "w90pp", dict(options)))
        steps.append(Step("w90", "w90", "pw2wan", dict(options)))
        # DFT bands at the points Wannier90 interpolated at: the deviation is measured there
        steps.append(Step("wbands", "bands", scf, {**options, "wannier_compare": True}))
    if "bader" in wanted:
        steps += _bader_steps(scf, calc, post)
    if "transport" in wanted:
        steps += _transport_steps(scf, calc, post)
    if "fermi_surface" in wanted:
        options = _pick(post_options, "fermi_kspacing", "fermi_nbnd", "fermi_interpolation")
        steps.append(Step("fsnscf", "nscf", scf, {"fermi": True, **options}))
    if "optics" in wanted:
        options = _pick(
            post_options,
            "optics_kspacing",
            "optics_nbnd",
            "optics_wmin_ev",
            "optics_wmax_ev",
            "optics_nw",
            "optics_smeartype",
            "optics_smear_ev",
            "optics_intrasmear_ev",
            "optics_shift_ev",
        )
        steps.append(Step("onscf", "nscf", scf, {"optics": True, **options}))
        steps.append(Step("epsilon", "eps", "onscf", dict(options)))
    lanczos: tuple[tuple[Property, StepKind, str, str, str], ...] = (
        ("tddfpt", "tdl", "tdlanczos", "tdspectrum", "molecule"),
        ("eels", "eels", "eelslanczos", "eelsspectrum", "eels"),
    )
    for prop, lanczos_kind, lanczos_name, spectrum_name, mode in lanczos:
        if prop in wanted:
            options = _pick(
                post_options,
                "tddfpt_itermax",
                "tddfpt_itermax_extrapolated",
                "tddfpt_extrapolation",
                "tddfpt_smear_ev",
                "tddfpt_wmin_ev",
                "tddfpt_wmax_ev",
                "tddfpt_step_ev",
                *(("eels_q",) if mode == "eels" else ()),
            )
            if "eels_q" in options:
                options["eels_q"] = list(options["eels_q"])
            steps.append(Step(lanczos_name, lanczos_kind, scf, {"mode": mode, **options}))
            steps.append(Step(spectrum_name, "tds", lanczos_name, {"mode": mode, **options}))
    if "hubbard_u" in wanted:
        steps.append(
            Step(
                "hp",
                "hp",
                scf,
                {"q_spacing": post.hp_q_spacing, "conv_thr_chi": post.hp_conv_thr_chi},
            )
        )
    if "gw" in wanted or "bse" in wanted:  # the BSE needs the GW run's screening and energies
        steps += _gw_steps(scf, calc, post)
    if "bse" in wanted:
        steps += _bse_steps(post)
    if coupled:
        steps += _coupling_nscf_steps(scf, calc, post, coupled[0])
    if wanted_phonons:  # last: nscf steps copy the SCF's outdir, ph.x fills it with scratch
        ph = _pick(post_options, "phonon_qspacing", "phonon_tr2", "phonon_mixing", "phonon_asr")
        band = {**ph, **_pick(post_options, "path_density", "path")}
        dos = {
            **ph,
            **_pick(post_options, "phonon_dos_qspacing", "phonon_dos_step_cm1"),
            "dos": True,
        }
        potential = {"parameters": {"fildvscf": epw.DVSCF}} if coupled else {}
        steps.append(Step("ph", "ph", scf, {**ph, **potential}))
        steps.append(Step("q2r", "q2r", "ph", dict(ph)))
        steps.append(Step("phbands", "matdyn", "q2r", band))
        steps.append(Step("phdos", "matdyn", "q2r", dos))
    if "mobility" in wanted:
        steps += _mobility_steps(calc, post)
    if "superconductivity" in wanted:
        steps += _supercond_steps(calc, post)
    if "vibrations" in wanted:
        scf_options = _pick(post_options, "phonon_tr2", "phonon_mixing")
        steps.append(Step("vib", "ph", scf, {**scf_options, "vibrations": True}))
    if "solvation" in wanted:
        options = _prefixed(post, "solvent_")
        steps.append(Step("solvvac", "environ", scf, {**options, "vacuum": True}))
        steps.append(Step("solvent", "environ", scf, options))
    return Workflow(label, calc, tuple(steps))


def plan_from_options(calc: PwCalculation, options: CalcOptions, name: str = "") -> Workflow:
    """The workflow of ``options.properties`` after ``calc`` (built from ``options``), or of
    ``options.study`` (a scan, core.workflow.studies)."""
    if options.study is not None:
        from pwgui.core.workflow.studies import plan_study

        return plan_study(calc, options, name)
    return plan_workflow(calc, options.properties, options.post, name)


def step_properties(step: Step) -> tuple[Property, ...]:
    """The properties a step serves: the nscf run serves DOS and PDOS, the root none."""
    if step.kind == "environ":
        return ("solvation",)
    if step.kind in ("bse", "excitons"):
        return ("bse",)
    if step.kind in ("a2f", "eliashberg") or step.options.get("superconductivity"):
        return ("superconductivity",)
    if step.kind in ("epw", "mob") or step.options.get("epw"):
        return ("mobility",)
    if step.kind in ("p2y", "yinit", "gw") or step.options.get("gw"):
        return ("gw",)
    if step.kind == "bands":
        return ("wannier",) if step.options.get("wannier_compare") else ("bands",)
    if step.kind in ("btp2i", "btp2t") or (step.kind == "nscf" and step.options.get("transport")):
        return ("transport",)
    if step.kind == "bader" or step.name in ("bader_valence", "bader_total"):
        return ("bader",)
    if step.kind == "eps":
        return ("optics",)
    if step.kind == "tdl":
        return ("tddfpt",)
    if step.kind == "eels" or (step.kind == "tds" and step.options.get("mode") == "eels"):
        return ("eels",)
    if step.kind == "tds":
        return ("tddfpt",)
    if step.kind == "nscf":
        if step.options.get("optics"):
            return ("optics",)
        if step.options.get("fermi"):
            return ("fermi_surface",)
        return ("wannier",) if step.options.get("wannier") else ("dos", "pdos")
    if step.kind in ("w90pp", "pw2wan", "w90"):
        return ("wannier",)
    if step.kind == "dos":
        return ("dos",)
    if step.kind == "projwfc":
        return ("wannier",) if step.options.get("wannier") else ("pdos",)
    if step.kind == "pp":
        return tuple(p for p, (name, _) in PP_PROPERTIES.items() if name == step.name)
    if step.kind == "hp":
        return ("hubbard_u",)
    if step.kind == "ph" and step.options.get("vibrations"):
        return ("vibrations",)
    if step.kind in ("ph", "q2r", "matdyn"):
        return ("phonons",)
    return ()


def unavailable_properties(calc: PwCalculation) -> dict[Property, str]:
    """Properties that cannot follow ``calc``, with the reason (the others are available;
    the steps' own checks still apply, e.g. a work function needs vacuum)."""
    calculation = str(calc.get("control", "calculation", "scf"))
    if calculation not in _ROOT_CALCULATIONS:
        reason = (
            f"Properties are computed after an SCF or a relaxation, not after "
            f"calculation='{calculation}'."
        )
        return dict.fromkeys(PROPERTIES, reason)
    out: dict[Property, str] = {}
    if int(calc.get("system", "nspin", 1) or 1) == 2 or calc.get("system", "noncolin", False):
        out["wannier"] = (
            "Wannier90 steps support spin-unpolarized calculations only: set Spin treatment "
            "to none."
        )
    ultrasoft = {
        kind: info.pseudo_type for kind, info in calc.pseudos.items() if info.is_ultrasoft_or_paw
    }
    paw = sorted(k for k, i in calc.pseudos.items() if i.pseudo_type == "PAW")
    if paw:
        out["tddfpt"] = (
            f"turbo_lanczos.x does not support PAW pseudopotentials ({', '.join(paw)}). "
            "Choose norm-conserving or ultrasoft files."
        )
    if ultrasoft:
        out["eels"] = (
            "turbo_eels.x supports norm-conserving pseudopotentials only: "
            + ", ".join(f"{k} is {t}" for k, t in sorted(ultrasoft.items()))
            + ". Choose ONCV or PseudoDojo files."
        )
    if int(calc.get("system", "nspin", 1) or 1) == 2 or calc.get("system", "noncolin", False):
        out["tddfpt"] = out["eels"] = "TDDFPT supports spin-unpolarized calculations only."
    if ultrasoft:
        out["optics"] = (
            "epsilon.x supports norm-conserving pseudopotentials only: "
            + ", ".join(f"{k} is {t}" for k, t in sorted(ultrasoft.items()))
            + ". Choose ONCV or PseudoDojo files."
        )
    blockers = [i for i in gw.gw_issues(calc, PostOptions()) if i.code in _GW_BLOCKERS]
    if blockers:
        out["gw"] = out["bse"] = blockers[0].message
    if (blocked := phonons_unsupported(calc)) is not None:
        out["phonons"] = blocked.message
    blocked = phonons_unsupported(calc) or epw.unsupported(calc)
    if blocked is not None:
        out["mobility"] = blocked.message
    blocked = phonons_unsupported(calc) or supercond.unsupported(calc)
    if blocked is not None:
        out["superconductivity"] = blocked.message
    if (blocked := phonons_unsupported(calc, molecule=True)) is not None:
        out["vibrations"] = blocked.message
    if (blocked := environ.unsupported(calc)) is not None:
        out["solvation"] = blocked.message
    noncollinear = calc.get("system", "noncolin", False) is True
    if int(calc.get("system", "nspin", 1) or 1) != 2:
        out["spin_density"] = (
            "Needs a spin-polarized (collinear) calculation: set Spin treatment in Hamiltonian."
        )
    if noncollinear:
        out["elf"] = "pp.x does not compute the ELF of a noncollinear calculation."
    if (calc.hubbard is None or not calc.hubbard.u) and not default_manifolds(calc.structure):
        out["hubbard_u"] = (
            "No transition-metal, lanthanide or actinide kind to compute U for: list the "
            "manifold (e.g. O 2p) in the Hubbard (DFT+U) section of Hamiltonian."
        )
    return out


#: the programs each property's steps run (the planner's, checked by the tests)
PROPERTY_PROGRAMS: Mapping[Property, tuple[str, ...]] = {
    "bands": ("pw.x",),
    "dos": ("pw.x", "dos.x"),
    "pdos": ("pw.x", "projwfc.x"),
    "charge_density": ("pp.x",),
    "spin_density": ("pp.x",),
    "elf": ("pp.x",),
    "work_function": ("pp.x",),
    "hubbard_u": ("pw.x", "hp.x"),
    "wannier": ("pw.x", "wannier90.x", "pw2wannier90.x", "projwfc.x"),  # projwfc.x: erfc fit
    "optics": ("pw.x", "epsilon.x"),
    "bader": ("pw.x", "pp.x", "bader"),
    "transport": ("pw.x", "btp2"),
    "fermi_surface": ("pw.x",),  # and IFermi, a Python library, when it is shown
    "tddfpt": ("pw.x", "turbo_lanczos.x", "turbo_spectrum.x"),
    "eels": ("pw.x", "turbo_eels.x", "turbo_spectrum.x"),
    "phonons": ("pw.x", "ph.x", "q2r.x", "matdyn.x"),
    "vibrations": ("pw.x", "ph.x"),
    "gw": ("pw.x", "p2y", "yambo"),
    "bse": ("pw.x", "p2y", "yambo", "ypp"),
    "mobility": ("pw.x", "projwfc.x", "ph.x", "q2r.x", "matdyn.x", "epw.x"),
    "superconductivity": ("pw.x", "projwfc.x", "ph.x", "q2r.x", "matdyn.x", "epw.x"),
    "solvation": ("pw.x", "pw-environ.x"),
}


def properties_missing_programs(cfg: Config) -> dict[Property, str]:
    """Properties whose programs are not found with ``cfg``, each with what to install or
    configure (decision D8). Cheap (file checks): no program runs."""
    from pwgui.core.codes.detect import missing_programs

    missing = missing_programs(cfg, {p for ps in PROPERTY_PROGRAMS.values() for p in ps})
    out: dict[Property, str] = {}
    for prop, programs in PROPERTY_PROGRAMS.items():
        reasons = [missing[p] for p in programs if p in missing]
        if reasons:
            out[prop] = " ".join(reasons)
    return out


#: other names for properties (the CLI's short forms)
ALIASES: Mapping[str, Property] = {
    "density": "charge_density",
    "charge": "charge_density",
    "spin": "spin_density",
    "workfunction": "work_function",
    "wf": "work_function",
    "hubbard": "hubbard_u",
    "u": "hubbard_u",
    "hp": "hubbard_u",
    "w90": "wannier",
    "wannier90": "wannier",
    "eps": "optics",
    "epsilon": "optics",
    "dielectric": "optics",
    "tddft": "tddfpt",
    "charges": "bader",
    "boltztrap": "transport",
    "boltztrap2": "transport",
    "btp2": "transport",
    "fermi": "fermi_surface",
    "ifermi": "fermi_surface",
    "absorption": "tddfpt",
    "lanczos": "tddfpt",
    "turbo_eels": "eels",
    "phonon": "phonons",
    "ph": "phonons",
    "dfpt": "phonons",
    "g0w0": "gw",
    "yambo": "gw",
    "quasiparticle": "gw",
    "excitons": "bse",
    "epw": "mobility",
    "mobilities": "mobility",
    "tc": "superconductivity",
    "supercond": "superconductivity",
    "eliashberg": "superconductivity",
    "a2f": "superconductivity",
    "vibration": "vibrations",
    "vib": "vibrations",
    "ir": "vibrations",
    "infrared": "vibrations",
    "environ": "solvation",
    "solvent": "solvation",
    "sccs": "solvation",
    "sscs": "solvation",
}


def parse_properties(text: str | Iterable[str]) -> list[Property]:
    """Properties from ``"bands,dos,work-function"`` (or a list of names): case and ``-``/``_``
    are ignored and :data:`ALIASES` accepted. Raises WorkflowError for an unknown name."""
    items = text.split(",") if isinstance(text, str) else list(text)
    out: list[Property] = []
    unknown: list[str] = []
    for item in items:
        key = item.strip().lower().replace("-", "_")
        if not key:
            continue
        prop = ALIASES.get(key.replace("_", ""), key)
        if prop in PROPERTIES:
            out.append(prop)
        else:
            unknown.append(item.strip())
    if unknown:
        raise WorkflowError(
            f"Unknown propert{'ies' if len(unknown) > 1 else 'y'} {', '.join(unknown)}: use "
            f"{', '.join(PROPERTIES)} (or density, spin, workfunction, hubbard)."
        )
    return list(dict.fromkeys(out))


def _bader_steps(scf: str, calc: PwCalculation, post: PostOptions) -> list[Step]:
    """pp.x cubes (all-electron valence + total for PAW, else the valence density) and the
    ``bader`` run that reads them from their step directories."""
    prefix = str(calc.get("control", "prefix", "pwgui"))
    valence = valence_electrons(calc)
    common = {
        "bader_method": post.bader_method,
        "bader_vacuum": post.bader_vacuum,
        "valence": valence,
        "tot_charge": float(calc.get("system", "tot_charge", 0.0) or 0.0),
    }
    if uses_all_electron(calc):
        cube, ref = f"{prefix}.plot17.cube", f"{prefix}.plot21.cube"
        steps = [
            Step("bader_valence", "pp", scf, {"plot_num": 17}),
            Step("bader_total", "pp", scf, {"plot_num": 21}),
        ]
        extra = {"reference_step": "bader_total", "cube": cube, "reference": ref}
        arguments = bader_arguments(cube, ref, post)
    else:
        cube = f"{prefix}.plot0.cube"
        steps = [Step("bader_valence", "pp", scf, {"plot_num": 0})]
        extra = {"cube": cube}
        arguments = bader_arguments(cube, None, post)
    steps.append(
        Step("bader", "bader", "bader_valence", {**common, **extra, "arguments": list(arguments)})
    )
    return steps


#: what no GW setting can change (core.qe.gw.gw_issues)
_GW_BLOCKERS = frozenset(
    f"gw.{c}"
    for c in (
        *("uspp", "spin", "functional", "hubbard", "metal", "magnetization", "periodic"),
        "slab_axis",
    )
)


def _prefixed(post: PostOptions, *prefixes: str) -> dict[str, Any]:
    return {
        f.name: getattr(post, f.name)
        for f in dataclasses.fields(post)
        if f.name.startswith(prefixes) and getattr(post, f.name) is not None
    }


def _bse_steps(post: PostOptions) -> list[Step]:
    """The absorption spectrum on the ``gw`` step's databases and, if the matrix is diagonalized,
    the list of its excitons."""
    options = _prefixed(post, "gw_", "bse_")
    screening = f"../gw/{gw.JOB}"
    run = ["-I", "../p2y", "-F", "yambo.in", "-J", f"{bse.JOB},{screening}"]
    steps = [Step("bse", "bse", "gw", {**options, "arguments": run})]
    if post.bse_solver == "diagonalization":
        jobs = f"{bse.LIST_JOB},../bse/{bse.JOB},{screening}"
        arguments = ["-I", "../p2y", "-J", jobs, "-e", "s"]
        steps.append(Step("excitons", "excitons", "bse", {**options, "arguments": arguments}))
    return steps


def _coupling_options(post: PostOptions, prop: Property) -> dict[str, Any]:
    if prop == "mobility":
        options = _prefixed(post, "mobility_", "wannier_")
        options["mobility_temperatures"] = list(post.mobility_temperatures)
    else:
        options = _prefixed(post, "supercond_", "wannier_")
        options["supercond_temperatures"] = list(post.supercond_temperatures)
        options["superconductivity"] = True
    options["wannier_projections"] = list(post.wannier_projections)
    options["wannier_win"] = dict(post.wannier_win)
    options.update(phonon_qspacing=post.phonon_qspacing, epw=True)
    if post.nbnd is not None:
        options["nbnd"] = post.nbnd
    return options


def _fits_projections(calc: PwCalculation, post: PostOptions) -> bool:
    return wannier.resolved_mode(calc, post) != "projections" and post.wannier_fit


def _coupling_nscf_steps(
    scf: str, calc: PwCalculation, post: PostOptions, prop: Property
) -> list[Step]:
    """The bands on the full coarse k-mesh and their projectability (for the Wannier functions)."""
    steps = [Step("enscf", "nscf", scf, _coupling_options(post, prop))]
    if _fits_projections(calc, post):
        marks = {"superconductivity": True} if prop == "superconductivity" else {}
        steps.append(Step("eproj", "projwfc", "enscf", {"wannier": True, "epw": True, **marks}))
    return steps


def _coupling_step(calc: PwCalculation, post: PostOptions, options: Mapping[str, Any]) -> Step:
    needs = ["enscf", *(["eproj"] if _fits_projections(calc, post) else [])]
    return Step("epw", "epw", "ph", {**options, "needs": needs})


def _supercond_steps(calc: PwCalculation, post: PostOptions) -> list[Step]:
    """The electron-phonon coupling, the Eliashberg function, Tc and the gap."""
    options = _coupling_options(post, "superconductivity")
    steps = [
        _coupling_step(calc, post, options),
        Step("a2f", "a2f", "epw", dict(options)),
        Step("tc", "eliashberg", "a2f", {**options, "solve": "tc"}),
    ]
    if post.supercond_gap != "none":
        steps.append(Step("gap", "eliashberg", "a2f", {**options, "solve": "gap", "needs": ["tc"]}))
    return steps


def _mobility_steps(calc: PwCalculation, post: PostOptions) -> list[Step]:
    """The electron-phonon coupling, then one run per carrier."""
    options = _coupling_options(post, "mobility")
    steps = [_coupling_step(calc, post, options)]
    for carrier in epw.carriers(post):
        own: dict[str, Any] = {"carrier": carrier}
        if epw.is_slab(calc.structure):
            own["slab"] = True
        steps.append(Step(f"mob_{carrier}", "mob", "epw", {**options, **own}))
    return steps


def _gw_steps(scf: str, calc: PwCalculation, post: PostOptions) -> list[Step]:
    """The nscf run, Yambo's preparation, the DFT bands along the path, the GW run and, if asked
    for, the cheaper runs of the convergence check."""
    options = _prefixed(post, "gw_")
    options["gw"] = True
    outdir = str(calc.get("control", "outdir", DEFAULT_OUTDIR))
    prefix = str(calc.get("control", "prefix", DEFAULT_PREFIX))
    save = posixpath.normpath(posixpath.join("..", "gwnscf", outdir, f"{prefix}.save"))
    run = ["-I", "../p2y", "-F", "yambo.in", "-J", gw.JOB]
    band_options = {"path_density": post.path_density, "path": post.path}
    steps = [
        Step("gwnscf", "nscf", scf, dict(options)),
        Step("p2y", "p2y", "gwnscf", {**options, "arguments": ["-I", save]}),
        Step("yinit", "yinit", "p2y", {**options, "arguments": ["-I", "../p2y"]}),
    ]
    if not kpath_issues(calc.structure):
        steps.append(
            Step("gwbands", "bands", scf, {**options, **_pick(band_options, *band_options)})
        )
    steps.append(Step("gw", "gw", "yinit", {**options, "arguments": run}))
    if post.gw_check:
        steps += [
            Step(
                point.name,
                "gw",
                "yinit",
                {
                    **options,
                    "check": point.parameter,
                    "check_bands": point.bands,
                    "check_block_ry": point.block_ry,
                    "arguments": run,
                },
            )
            for point in gw.check_points(calc, post)
        ]
    return steps


def _transport_steps(scf: str, calc: PwCalculation, post: PostOptions) -> list[Step]:
    """A dense irreducible nscf run, ``btp2 interpolate`` and ``btp2 integrate``."""
    options = {
        "transport_kspacing": post.transport_kspacing,
        "transport_multiplier": post.transport_multiplier,
        "transport_window_ev": post.transport_window_ev,
        "transport_temperatures": list(post.transport_temperatures),
        **_pick(
            {
                "transport_nbnd": post.transport_nbnd,
                "transport_scissor_ev": post.transport_scissor_ev,
            },
            "transport_nbnd",
            "transport_scissor_ev",
        ),
    }
    directory = dft_directory(nscf_for(calc, post), "tnscf")
    return [
        Step("tnscf", "nscf", scf, {"transport": True, **options}),
        Step(
            "btp2i",
            "btp2i",
            "tnscf",
            {**options, "arguments": list(interpolate_arguments(directory, post))},
        ),
        Step(
            "btp2t",
            "btp2t",
            "btp2i",
            {**options, "dft_step": "tnscf", "arguments": list(integrate_arguments(post))},
        ),
    ]


def _pick(values: Mapping[str, Any], *names: str) -> dict[str, Any]:
    return {n: values[n] for n in names if values.get(n) is not None}


__all__ = [
    "ALIASES",
    "PP_PROPERTIES",
    "PROPERTIES",
    "Property",
    "parse_properties",
    "plan_from_options",
    "plan_workflow",
    "step_properties",
    "unavailable_properties",
]
