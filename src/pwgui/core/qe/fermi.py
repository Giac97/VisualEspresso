# SPDX-License-Identifier: GPL-3.0-or-later
"""The run behind a Fermi surface (M9 WP4): a dense pw.x ``nscf`` run on the irreducible mesh.

IFermi interpolates its bands with BoltzTraP2 when the surface is shown
(:mod:`pwgui.core.workflow.fermi_data`). BoltzTraP2 finds the symmetry by itself, so pw.x must have
found the same one, as for transport (``transport.pw_finds_symmetry``).
"""

from __future__ import annotations

from pwgui.core.qe.options import PostOptions, build_nscf
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.transport import pw_finds_symmetry
from pwgui.core.qe.validate import Issue


def fermi_issues(scf: PwCalculation, post: PostOptions) -> list[Issue]:
    issues: list[Issue] = []

    def error(code: str, message: str, where: str) -> None:
        issues.append(Issue("error", f"fermi.{code}", message, where))

    if not all(scf.structure.pbc):
        error(
            "periodic",
            "Fermi surfaces are for 3D periodic crystals: slabs and molecules are not supported.",
            "structure",
        )
    elif not pw_finds_symmetry(scf.structure):
        error(
            "orientation",
            "pw.x does not see the full symmetry of this crystal, because its cell is turned away "
            "from the usual axes, and the bands cannot be interpolated. Use the standardized "
            "primitive cell (Build → Supercell / Transform…, or 'pwgui build primitive').",
            "structure",
        )
    if str(scf.get("system", "occupations", "fixed")) == "fixed":
        error(
            "insulator",
            "Fixed occupations are for insulators, which have no Fermi surface. Use smearing.",
            "system.occupations",
        )
    if scf.get("system", "noncolin", False) and any(float(m) != 0 for m in _moments(scf)):
        error(
            "noncollinear_magnet",
            "Fermi surfaces of noncollinear magnets are not supported: their moments change the "
            "symmetry of the bands. Use collinear spins, or spin–orbit coupling without moments.",
            "system.noncolin",
        )
    if post.fermi_kspacing <= 0:
        error("kspacing", "The k-spacing must be positive.", "fermi.kspacing")
    return issues


def _moments(scf: PwCalculation) -> list[float]:
    given = scf.params().get("system", {}).get("starting_magnetization", {})
    return [float(m) for m in given.values()] if isinstance(given, dict) else []


def nscf_for(scf: PwCalculation, post: PostOptions) -> PwCalculation:
    """The dense nscf run: irreducible mesh, tetrahedra for the Fermi level."""
    return build_nscf(
        scf,
        PostOptions(
            nbnd=post.fermi_nbnd,
            nscf_kspacing=post.fermi_kspacing,
            nscf_occupations="tetrahedra_opt",
        ),
    )


__all__ = ["fermi_issues", "nscf_for"]
