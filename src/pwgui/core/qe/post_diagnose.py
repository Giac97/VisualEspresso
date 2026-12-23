# SPDX-License-Identifier: GPL-3.0-or-later
"""Why a post-processing run (dos.x, projwfc.x, pp.x) or ph.x failed.

The programs stop through ``errore``, which writes the ``CRASH`` file that
:class:`~pwgui.core.run.local.RunResult` condenses into ``crash_message``. The rules below
match the exact message texts of QE 7.5's sources (``PW/src/pw_restart_new.f90``,
``PP/src/projwfc.f90``, ``PP/src/postproc.f90``, ``PP/src/dos.f90``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pwgui.core.qe.pw_out import Diagnosis

if TYPE_CHECKING:
    from pwgui.core.run.local import RunResult

#: (message text, code, explanation, suggestion)
_RULES: tuple[tuple[str, str, str, str], ...] = (
    (
        "fatal error reading xml file",
        "post.missing_save",
        "The program could not read the parent run's data-file-schema.xml.",
        "Check that the parent pw.x step finished and that its outdir (out/pwgui.save) is "
        "still there; run the workflow again if it was removed.",
    ),
    (
        "Cannot project on zero atomic wavefunctions!",
        "post.no_atomic_wfc",
        "The pseudopotentials have no atomic wavefunctions (PP_CHI) to project on.",
        "Choose pseudopotentials that include atomic wavefunctions (e.g. from SSSP or "
        "pslibrary) for a projected DOS, or ask only for the total DOS.",
    ),
    (
        "LU factorization failed",  # EPW's prtmeff: the conductivity tensor is singular
        "mobility.no_states",
        "Too few points of the fine mesh lie in the energy window at the band edge, so there is no "
        "conductivity to invert.",
        "Use a finer mesh for the mobility (fine mesh spacing), as light carriers need, or a wider "
        "energy window; then resume the workflow.",
    ),
    (
        "initial guess for gap edge should be > 0",  # EPW's McMillan estimate is 0 (or NaN)
        "supercond.no_attraction",
        "The electron-phonon coupling is too weak for any superconductivity, even with a small μ*.",
        "Check the interpolated bands and the density of states at the Fermi level; a metal such "
        "as Cu or Na has no phonon-mediated superconductivity to find.",
    ),
    (
        "Wrong plot_num",
        "post.plot_num",
        "pp.x does not know the quantity asked for (plot_num).",
        "Use one of the plot_num values of the pp.x documentation; PWGui asks for 0 (density), "
        "6 (spin density), 8 (ELF) and 11 (electrostatic potential).",
    ),
    (
        "tetrahedra integration only with automatic",
        "post.tetra_mesh",
        "dos.x was asked for tetrahedra on a run without an automatic k-point mesh.",
        "Run the nscf step with an automatic mesh (the default) or use Gaussian broadening.",
    ),
    (
        "Post-processing with constrained magnetization is not available yet",
        "post.constrained_magnetization",
        "pp.x cannot post-process this quantity for a run with constrained magnetization or "
        "two Fermi energies.",
        "Plot the charge or spin density instead, or rerun without the constraint.",
    ),
)

#: ph.x stops without an error message (``phqscf.f90``): the reason is only in its output
_PH_NOT_CONVERGED = "No convergence has been achieved"


def _phonon_not_converged(run: RunResult) -> bool:
    if run.stdout_path.name != "ph.out":
        return False
    try:
        return _PH_NOT_CONVERGED in run.stdout_path.read_text(errors="replace")
    except OSError:
        return False


def _neb_stop(run: RunResult) -> Diagnosis | None:
    """neb.x exits 1 without an error message when it runs out of steps or an SCF fails."""
    from pwgui.core.qe.neb import parse_output

    if run.stdout_path.name != "neb.out":
        return None
    try:
        parser = parse_output(run.stdout_path.read_text(errors="replace").splitlines())
    except OSError:
        return None
    if parser.scf_failed_image is not None:
        return Diagnosis(
            "neb.scf_not_converged",
            f"The SCF of image {parser.scf_failed_image} did not converge.",
            "Lower mixing_beta or raise the number of SCF steps; atoms too close in the first "
            "guess of the path cause this too.",
        )
    if parser.out_of_steps:
        error = parser.iterations[-1].error_ev_ang if parser.iterations else None
        left = f" (error {error:.3f} eV/Å)" if error is not None else ""
        return Diagnosis(
            "neb.not_converged",
            f"The path did not converge within its steps{left}.",
            "Resume the workflow: neb.x goes on from the last path.",
        )
    return None


def _yambo_error(run: RunResult) -> Diagnosis | None:
    """p2y and yambo exit with 0 on errors and say why only in their logs."""
    from pwgui.core.qe.gw import error_message
    from pwgui.core.run.jobfile import has_nan

    if run.stdout_path.name not in ("p2y.out", "yambo.out"):
        return None
    message = error_message(run.stdout_path.parent)
    if message is None:
        if run.stdout_path.name == "yambo.out" and has_nan(run.stdout_path.parent, "yambo"):
            return Diagnosis(
                "gw.nan",
                "Yambo finished, but its quasiparticle energies are not numbers (NaN).",
                "Resume the workflow: it computes this step again. The same input usually works "
                "the second time; if not, change the number of MPI processes.",
            )
        return None
    if "symmorphic" in message:
        return Diagnosis(
            "gw.symmorphic",
            f"p2y refuses the nscf run's symmetries ({message}).",
            "Run the nscf calculation with force_symmorphic = .true. (PWGui sets it).",
        )
    return Diagnosis(
        "gw.yambo",
        f"Yambo stopped: {message}.",
        "See the report (r-gw…) and the log (l-gw…, or LOG/) in the step's directory. Errors "
        "about the parallel distribution need fewer MPI processes.",
    )


def _epw_nan(run: RunResult) -> Diagnosis | None:
    """EPW writes a coupling of NaN and reports success."""
    from pwgui.core.run.jobfile import has_nan

    if run.stdout_path.name != "epw.out" or not has_nan(run.stdout_path.parent, "epw.x"):
        return None
    return Diagnosis(
        "epw.nan",
        "EPW finished, but its electron-phonon coupling is not a number (NaN).",
        "With ultrasoft or PAW pseudopotentials, use ecutrho = 4 × ecutwfc or norm-conserving "
        "files; else check the potentials' files of the ph.x step.",
    )


def diagnose_post(run: RunResult) -> list[Diagnosis]:
    """Diagnoses of a failed dos.x/projwfc.x/pp.x run (empty when nothing matches or it
    succeeded; its summary still carries the crash message)."""
    if run.status != "failed":
        return []
    text = run.crash_message or run.stderr_message or ""
    for needle, code, explanation, suggestion in _RULES:
        if needle in text:
            return [Diagnosis(code, f"{explanation} ({text.strip()})", suggestion)]
    if (stop := _neb_stop(run)) is not None:
        return [stop]
    if (stop := _yambo_error(run)) is not None:
        return [stop]
    if (stop := _epw_nan(run)) is not None:
        return [stop]
    if _phonon_not_converged(run):
        return [
            Diagnosis(
                "phonon.not_converged",
                "ph.x did not converge the response to an atomic displacement.",
                "Lower ph.x's mixing (alpha_mix(1) = 0.3, or 0.1 for metals), use a denser "
                "k-mesh or a larger smearing for a metal, or loosen tr2_ph.",
            )
        ]
    return []


__all__ = ["diagnose_post"]
