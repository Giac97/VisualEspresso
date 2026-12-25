# SPDX-License-Identifier: GPL-3.0-or-later
"""The codes PWGui runs (M5 WP6, decision D8): their programs, how each program runs, how to
read a code's version, where to get it.

PWGui finds codes, never installs them. A code's directory is a :class:`~pwgui.config.Config`
key (:attr:`Code.config_key`): ``qe.bin_dir`` for Quantum ESPRESSO, ``codes.<name>.bin_dir``
for the others (:mod:`pwgui.core.codes.detect` resolves them).

A :class:`Program` says how a workflow step runs it: on the job's MPI ranks or serially,
whether it takes k-point pools, how it gets its input, and how its success shows. QE programs
print ``JOB DONE`` and leave a ``CRASH`` file on errors. Wannier90 writes its log to
``<seedname>.wout`` and, built without MPI, exits with status 0 even on errors (Fortran
``STOP`` in ``io_error``, Wannier90 3.1): only ``All done`` in its log means success.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from pwgui.errors import PwguiError


class CodeError(PwguiError):
    """An unknown code or program."""


@dataclass(frozen=True)
class Program:
    """An executable and how a workflow step runs it."""

    executable: str  # unique; a step's input and output are named after it
    code: str
    mpi: bool = True  # runs on the job's MPI ranks (else serially)
    pools: bool = False  # takes k-point pools (-nk)
    pool_per_rank: bool = False  # stops unless every MPI process is its own pool
    input_flag: str | None = "-in"  # input given as ``<flag> <file>``; None: by its arguments
    done_marker: str | None = "JOB DONE"  # printed on success; None: exit status 0 is enough
    log: str | None = None  # file (glob) the marker is written to; None: the program's stdout
    fail_files: tuple[str, ...] = ("CRASH",)  # files (globs) whose presence means failure
    #: result files (globs) in which a NaN means failure, whatever the program says
    nan_files: tuple[str, ...] = ()
    #: files (globs, in the step's directory) it reports its progress to, beside stdout; the
    #: newest one counts
    live_logs: tuple[str, ...] = ()
    file: str = ""  # its name on disk, if that is not ``executable``
    #: text that only the right build of ``file`` contains: another code's build of it in the
    #: same place is not this program
    build_mark: bytes = b""

    @property
    def file_name(self) -> str:
        return self.file or self.executable


@dataclass(frozen=True)
class Code:
    """A code: its programs, where to get it, how to cite it and how to read its version."""

    name: str
    title: str
    executables: tuple[str, ...]  # the programs PWGui uses, the probed one first
    url: str
    licence: str
    citation: str
    install: str  # what to install, for messages naming a missing program
    #: arguments that make the first executable print its version; None: QE's banner (the
    #: program reads an empty input); () : not probed (the version is not known yet)
    probe_args: tuple[str, ...] | None = None
    #: built with an MPI library of its own: runs with ``codes.<name>.mpirun``, or the launcher
    #: next to its programs (another MPI's launcher starts N independent copies)
    own_mpi: bool = False
    version_pattern: str = ""  # regex whose group 1 is the version, in the probe's output

    @property
    def config_key(self) -> str:
        return "qe.bin_dir" if self.name == "qe" else f"codes.{self.name}.bin_dir"

    @property
    def config_attr(self) -> str:
        return "qe_bin_dir" if self.name == "qe" else f"{self.name}_bin_dir"


CODES: Mapping[str, Code] = {
    c.name: c
    for c in (
        Code(
            "qe",
            "Quantum ESPRESSO",
            (
                "pw.x",
                "dos.x",
                "projwfc.x",
                "pp.x",
                "hp.x",
                "pw2wannier90.x",
                "epsilon.x",
                "turbo_lanczos.x",
                "turbo_eels.x",
                "turbo_spectrum.x",
                "ph.x",
                "q2r.x",
                "matdyn.x",
                "neb.x",
                "epw.x",
            ),
            "https://www.quantum-espresso.org",
            "GPL-2.0-or-later",
            "P. Giannozzi et al., J. Phys.: Condens. Matter 21, 395502 (2009); 29, 465901 (2017)",
            "Quantum ESPRESSO 7.5 with its post-processing programs (PP), HP and PHonon, e.g. "
            "'conda install -c conda-forge qe'",
        ),
        Code(
            "wannier90",
            "Wannier90",
            ("wannier90.x", "postw90.x"),
            "https://wannier.org",
            "GPL-2.0-or-later",
            "G. Pizzi et al., J. Phys.: Condens. Matter 32, 165902 (2020)",
            "Wannier90 3.x (wannier90.x), e.g. 'conda install -c conda-forge wannier90'; "
            "pw2wannier90.x comes with Quantum ESPRESSO",
            probe_args=("-v",),
            version_pattern=r"Wannier90:\s*(\S+)",
        ),
        Code(
            "bader",
            "Bader charge analysis",
            ("bader",),
            "https://henkelmanlab.org/code/bader",
            "GPL",
            "W. Tang, E. Sanville, G. Henkelman, J. Phys.: Condens. Matter 21, 084204 (2009)",
            "the bader program of the Henkelman group (henkelmanlab.org/code/bader)",
            probe_args=(),
        ),
        Code(
            "boltztrap2",
            "BoltzTraP2",
            ("btp2",),
            "https://gitlab.com/sousaw/BoltzTraP2",
            "GPL-3.0-or-later",
            "G. K. H. Madsen, J. Carrete, M. J. Verstraete, Comput. Phys. Commun. 231, 140 (2018)",
            "BoltzTraP2 (the btp2 command), e.g. 'pip install BoltzTraP2'",
            probe_args=(),
        ),
        Code(
            "yambo",
            "Yambo",
            ("yambo", "p2y", "ypp"),
            "https://www.yambo-code.eu",
            "GPL-2.0",
            "D. Sangalli et al., J. Phys.: Condens. Matter 31, 325902 (2019)",
            "Yambo 5.x (yambo, p2y, ypp), e.g. 'conda create -n yambo -c conda-forge yambo' "
            "(its own environment)",
            probe_args=("-version",),
            own_mpi=True,
            version_pattern=r"Ver\.\s*(\S+)",
        ),
        Code(
            "environ",
            "Environ",
            ("pw-environ.x",),
            "https://environ.readthedocs.io",
            "GPL-2.0-or-later",
            "O. Andreussi, I. Dabo, N. Marzari, J. Chem. Phys. 136, 064102 (2012)",
            "a second Quantum ESPRESSO 7.x whose pw.x was built with Environ 3.x "
            "(configure --with-environ)",
        ),
        # builders use these two directly (core/structure): no workflow step runs them
        Code(
            "packmol",
            "Packmol",
            ("packmol",),
            "https://github.com/m3g/packmol",
            "MIT",
            "L. Martínez et al., J. Comput. Chem. 30, 2157 (2009)",
            "Packmol, e.g. 'conda install -c conda-forge packmol'",
            probe_args=("--version",),
            version_pattern=r"(?:[Vv]ersion|packmol)\s+(\d\S*)",
        ),
        Code(
            "tblite",
            "tblite (GFN-xTB)",
            ("tblite",),
            "https://github.com/tblite/tblite",
            "LGPL-3.0-or-later",
            "C. Bannwarth et al., WIREs Comput. Mol. Sci. 11, e1493 (2021)",
            "tblite, e.g. 'conda install -c conda-forge tblite'",
            probe_args=("--version",),
            version_pattern=r"tblite version\s+(\S+)",
        ),
    )
}

#: in parallel Yambo writes one log per process: the first one speaks for all (a resumed run's
#: ends in _01, _02, …)
_YAMBO_LOGS = ("LOG/l[-_]*_CPU_1", "LOG/l[-_]*_CPU_1_[0-9]*", "l[-_]*")

#: how workflow steps run each program; programs of codes whose steps are not built yet are
#: added with those steps, after checking their behaviour on a real install
PROGRAMS: Mapping[str, Program] = {
    p.executable: p
    for p in (
        Program("pw.x", "qe", pools=True),
        # pw.x of a QE built with Environ (M6 WP6). Any other pw.x takes --environ, ignores it and
        # prints JOB DONE: only the timings of Environ's own routines show that it ran
        Program(
            "pw-environ.x",
            "environ",
            pools=True,
            done_marker="Environ routines",
            file="pw.x",
            build_mark=b"Environ Setup Summary",
        ),
        # dos.x divides its tetrahedra over the ranks (identical output, pools too; QE 7.5)
        Program("dos.x", "qe", pools=True),
        Program("projwfc.x", "qe", pools=True),
        Program("pp.x", "qe", pools=True),
        Program("hp.x", "qe", pools=True),
        Program("pw2wannier90.x", "qe"),
        Program("epsilon.x", "qe"),
        Program("turbo_lanczos.x", "qe"),
        Program("turbo_eels.x", "qe"),
        Program("turbo_spectrum.x", "qe", mpi=False),
        Program("ph.x", "qe", pools=True),
        Program("neb.x", "qe", pools=True),
        Program("q2r.x", "qe", mpi=False),  # seconds, and little of it is parallel
        Program("matdyn.x", "qe", mpi=False),
        # EPW 5.9 prints no JOB DONE (M6 WP9)
        Program(
            "epw.x",
            "qe",
            pool_per_rank=True,
            done_marker="Total program execution",
            live_logs=("*.wout",),  # Wannier90 inside EPW: minutes without a line on stdout
            nan_files=("decay.epmate", "decay.epmatp"),  # the coupling; EPW goes on with NaN
        ),
        Program("bands.x", "qe", pools=True),  # core.qe.post writes its input; no step runs it
        Program(  # btp2 interpolate / integrate: no MPI, success is its exit status
            "btp2",
            "boltztrap2",
            mpi=False,
            input_flag=None,
            done_marker=None,
            fail_files=(),
        ),
        Program(
            "bader",
            "bader",
            mpi=False,
            input_flag=None,
            done_marker="NUMBER OF ELECTRONS",
            fail_files=(),
        ),
        # Yambo 5.3 (M6 WP7): p2y and yambo exit with 0 on errors and print nothing in parallel;
        # success is the last section of their reports (a resumed run's report ends in _01)
        Program(
            "p2y",
            "yambo",
            mpi=False,
            input_flag=None,
            done_marker="P2Y completed",
            log="l_p2y*",
            fail_files=(),
            live_logs=_YAMBO_LOGS,
        ),
        Program(
            "yambo",
            "yambo",
            input_flag=None,
            done_marker="Game Over",
            log="r[-_]*",
            fail_files=(),
            # seen once in 25 runs of the same input: every energy NaN, then "Game Over"
            nan_files=("o-*.qp*",),
            live_logs=_YAMBO_LOGS,
        ),
        # ends with "Game Over" even without the databases it needs: its table is the proof
        Program(
            "ypp",
            "yambo",
            mpi=False,
            input_flag=None,
            done_marker="Strength",
            log="o-*.exc_qpt1_E_sorted*",
            fail_files=(),
            live_logs=_YAMBO_LOGS,
        ),
        Program(
            "wannier90.x",
            "wannier90",
            mpi=False,
            input_flag=None,
            done_marker="All done: wannier90 exiting",
            log="*.wout",
            fail_files=("*.werr",),
            live_logs=("*.wout",),
        ),
    )
}


def code(name: str) -> Code:
    try:
        return CODES[name]
    except KeyError:
        raise CodeError(f"Unknown code {name!r}; known: {', '.join(CODES)}.") from None


def code_of(executable: str) -> Code:
    """The code an executable belongs to (QE for unknown ``*.x`` programs)."""
    for c in CODES.values():
        if executable in c.executables:
            return c
    program = PROGRAMS.get(executable)
    if program is not None:
        return CODES[program.code]
    if executable.endswith(".x"):
        return CODES["qe"]
    raise CodeError(f"{executable} belongs to no code PWGui knows.")


def file_name(executable: str) -> str:
    """The name on disk of a program (core.codes.registry)."""
    return PROGRAMS[executable].file_name if executable in PROGRAMS else executable


def program(executable: str) -> Program:
    """How a step runs ``executable``. Raises CodeError for programs without a convention."""
    try:
        return PROGRAMS[executable]
    except KeyError:
        raise CodeError(f"PWGui does not know how to run {executable}.") from None


#: programs that are pw.x: their output, progress and errors are read alike
PW_PROGRAMS = frozenset(p.executable for p in PROGRAMS.values() if p.file_name == "pw.x")


__all__ = [
    "CODES",
    "PROGRAMS",
    "PW_PROGRAMS",
    "Code",
    "CodeError",
    "Program",
    "code",
    "code_of",
    "file_name",
    "program",
]
