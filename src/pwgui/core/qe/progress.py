# SPDX-License-Identifier: GPL-3.0-or-later
"""How far a running step got (M6 WP10): one parser per program, all with the same answer.

A :class:`StepParser` follows a program's output (and the log files it writes beside it,
:attr:`~pwgui.core.codes.registry.Program.live_logs`) line by line. Its :class:`StepProgress`
says in words where the program is, which fraction of the step or of its present stage is done,
and holds the series worth plotting. :class:`TimeLeft` turns fractions into a time, and says
nothing until it has seen enough.

pw.x's SCF, forces and geometries have their own parser (:mod:`pwgui.core.qe.pw_out`).
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pwgui.core.codes.registry import PW_PROGRAMS
from pwgui.core.qe.neb import NebOutParser
from pwgui.core.qe.phonon import PhOutParser

#: no estimate before this fraction was done, and this many seconds were watched
MIN_FRACTION = 0.05
MIN_SECONDS = 10.0


@dataclass(frozen=True)
class Series:
    """Something that converges: one plot, and one column of the step's table."""

    name: str
    title: str
    x_label: str
    y_label: str
    x: tuple[float, ...]
    y: tuple[float, ...]
    log: bool = False
    threshold: float | None = None
    threshold_label: str = ""


@dataclass(frozen=True)
class StepProgress:
    text: str = ""
    #: what ``fraction`` is a fraction of; empty: the whole step
    stage: str = ""
    fraction: float | None = None  # 0 to 1; None: not known
    remaining_s: float | None = None  # the program's own estimate for its stage
    series: tuple[Series, ...] = ()


class StepParser:
    """Follows the output of one program; feed the outputs of earlier attempts first."""

    def feed(self, line: str) -> None:
        raise NotImplementedError

    def progress(self) -> StepProgress:
        raise NotImplementedError


class KPointParser(StepParser):
    """pw.x ``nscf`` and ``bands`` runs with ``verbosity = 'high'``: the k-points of the first
    pool. An SCF prints the same lines in every iteration and says nothing here."""

    _START = re.compile(r"^\s*Band Structure Calculation")
    _POINT = re.compile(r"^\s*Computing kpt #:\s*(\d+)\s+of\s+(\d+)")
    _END = re.compile(r"^\s*End of band structure calculation")

    def __init__(self) -> None:
        self._on = False
        self._point: tuple[int, int] | None = None

    def feed(self, line: str) -> None:
        if self._START.match(line):
            self._on = True
        elif self._END.match(line):
            self._on, self._point = False, None
        elif self._on and (m := self._POINT.match(line)):
            self._point = int(m[1]), int(m[2])

    def progress(self) -> StepProgress:
        if self._point is None:
            return StepProgress()
        k, n = self._point
        return StepProgress(f"k-point {k} of {n}", fraction=(k - 1) / n)


class PhononParser(StepParser):
    """ph.x: q-points, representations and the convergence of the present one."""

    _RESIDUE = re.compile(r"\|ddv_scf\|\^2 =\s*(\S+)")
    _ITER = re.compile(r"^\s*iter #\s*(\d+)\s+total cpu time")

    def __init__(self, tr2: float | None = None) -> None:
        self._ph = PhOutParser()
        self._tr2 = tr2
        self._iteration = 0
        self._x: list[float] = []
        self._y: list[float] = []

    def feed(self, line: str) -> None:
        self._ph.feed(line)
        if m := self._ITER.match(line):
            self._iteration = int(m[1])
            if self._iteration == 1:
                self._x, self._y = [], []
        elif (m := self._RESIDUE.search(line)) and self._iteration:
            self._x.append(self._iteration)
            self._y.append(_float(m[1]))

    def progress(self) -> StepProgress:
        p = self._ph.progress
        if p is None:
            return StepProgress()
        fraction = None
        if p.n_q:
            within = (p.irrep - 1) / p.n_irreps if p.irrep and p.n_irreps else 0.0
            fraction = min(1.0, (p.q - 1 + within) / p.n_q)
        series = Series(
            "residue",
            "Potential response",
            "Iteration",
            "|ddv_scf|²",
            tuple(self._x),
            tuple(self._y),
            log=True,
            threshold=self._tr2,
            threshold_label="tr2_ph",
        )
        return StepProgress(p.text(), fraction=fraction, series=(series,) if self._x else ())


class NebParser(StepParser):
    """neb.x: the barrier and the largest error at each path step."""

    _THRESHOLD = re.compile(r"^\s*path_thr\s*=\s*(\S+) eV / A")

    def __init__(self) -> None:
        self._neb = NebOutParser()
        self._thr: float | None = None

    def feed(self, line: str) -> None:
        self._neb.feed(line)
        if m := self._THRESHOLD.match(line):
            self._thr = _float(m[1])

    def progress(self) -> StepProgress:
        steps = self._neb.iterations
        series = []
        barriers = [(s.index, s.forward_ev) for s in steps if s.forward_ev is not None]
        errors = [(s.index, s.error_ev_ang) for s in steps if s.error_ev_ang is not None]
        if barriers:
            x, y = zip(*barriers, strict=True)
            series.append(Series("barrier", "Barrier", "Path step", "Barrier (eV)", x, y))
        if errors:
            x, y = zip(*errors, strict=True)
            title, label = "Largest error", "Error (eV/Å)"
            series.append(
                Series("error", title, "Path step", label, x, y, True, self._thr, "path_thr")
            )
        return StepProgress(self._neb.text(), series=tuple(series))


class WannierParser(StepParser):
    """Wannier90's ``<seed>.wout``: the spread at each iteration."""

    _DISENTANGLE = re.compile(r"^\s*(\d+)\s+.*<-- DIS")
    _SPREAD = re.compile(r"^\s*(\d+)\s+(-?\d\S*)\s+(\S+)\s+(\d+\.\d+)\s+\S+\s+<-- CONV")

    def __init__(self) -> None:
        self._text = ""
        self._x: list[float] = []
        self._y: list[float] = []

    def feed(self, line: str) -> None:
        if m := self._DISENTANGLE.match(line):
            self._text = f"disentanglement, iteration {m[1]}"
        elif m := self._SPREAD.match(line):
            if int(m[1]) == 0:
                self._x, self._y = [], []
            self._x.append(int(m[1]))
            self._y.append(_float(m[4]))
            self._text = f"Wannier functions, iteration {m[1]}, spread {float(m[4]):.3f} Å²"

    def progress(self) -> StepProgress:
        series = Series(
            "spread", "Total spread", "Iteration", "Spread (Å²)", tuple(self._x), tuple(self._y)
        )
        return StepProgress(self._text, series=(series,) if self._x else ())


class EpwParser(StepParser):
    """epw.x: the Wannier functions (its ``.wout``), the coupling at each coarse q-point, the
    fine q-points, the iterations of the Boltzmann equation, and those of the Eliashberg equations
    (the gap at each temperature)."""

    _KPOINT = re.compile(r"^\s*(\d+) of\s+(\d+) on ionode")
    _STAGE = re.compile(r"^\s*(AMN|MMN)\b(?! calculated)")
    _Q = re.compile(r"^\s*q\(\s*(\d+)\s*\) = \(")
    _FINE = re.compile(r"^\s*Progression iq \(fine\) =\s*(\d+)\s*/\s*(\d+)")
    _FINE_START = re.compile(r"^\s*We only need to compute\s+(\d+) q-points")
    _SERTA = re.compile(r"^\s*BTE in the self-energy relaxation time")
    _ITERATION = re.compile(r"^\s*Iteration number:\s*(\d+)")
    _ROW = re.compile(r"^\s+(\d+\.\d{3})\s+-?\d+\.\d+\s+\S+E[+-]\d+\s+\S+\s+(\S+)\s+\S+\s+\S+\s*$")
    _MORE = re.compile(r"^\s+(-?\d\.\d+E[+-]\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$")
    _CHANGE = re.compile(r"^\s+(\S+)\s+Max error")

    _GAP_TEMPERATURE = re.compile(r"^\s*temp\(\s*(\d+)\)\s*=\s*(\S+) K")
    _GAP_ROW = re.compile(r"^\s+(\d+)\s+\S+E[+-]\d+\s+\S+E[+-]\d+\s+(-?\d\.\d+E[+-]\d+)")
    _EIGENVALUE_HEAD = re.compile(r"^\s*\(K\)\s+eigenvalue")
    _EIGENVALUE = re.compile(r"^\s+(\d+\.\d+)\s+(\d+\.\d+)\s+\d+\s+\d+\.\d+\s+\d+\s*$")

    def __init__(
        self,
        coarse_q: int | None = None,
        temperatures: int | None = None,
        fine: str = "scattering",
    ) -> None:
        """``temperatures``: of the Eliashberg equations. ``fine``: what the fine q-points give."""
        self._coarse_q = coarse_q
        self._temperatures = temperatures
        self._fine = fine
        self._gap_at: tuple[int, float] | None = None
        self._gap: dict[int, float] = {}
        self._gaps: dict[float, float] = {}
        self._eigenvalues: dict[float, float] | None = None
        self._wannier = WannierParser()
        self._now = StepProgress()
        self._stage = ""
        self._iteration: int | None = None
        self._temperature: float | None = None
        self._diagonal: list[float] = []
        self._mobility: dict[int, float] = {}
        self._change: dict[int, float] = {}
        self._field = False

    def feed(self, line: str) -> None:
        if "<--" in line:
            self._wannier.feed(line)
            self._now = self._wannier.progress()
        elif m := self._GAP_TEMPERATURE.match(line):
            self._gap_at, self._gap = (int(m[1]), _float(m[2])), {}
        elif self._gap_at is not None:
            if m := self._GAP_ROW.match(line):
                self._gap[int(m[1])] = _float(m[2])
            elif "Convergence was reached in nsiter" in line and self._gap:
                self._gaps[self._gap_at[1]] = self._gap[max(self._gap)]
        elif self._EIGENVALUE_HEAD.match(line):
            self._eigenvalues = {}
        elif self._eigenvalues is not None:
            if m := self._EIGENVALUE.match(line):
                self._eigenvalues[_float(m[1])] = _float(m[2])
        elif m := self._STAGE.match(line):
            self._stage = "projections" if m[1] == "AMN" else "overlaps"
        elif self._stage and (m := self._KPOINT.match(line)):
            k, n = int(m[1]), int(m[2])
            self._now = StepProgress(f"{self._stage}, k-point {k} of {n}", self._stage, (k - 1) / n)
        elif m := self._Q.match(line):
            q, total = int(m[1]), self._coarse_q
            self._now = StepProgress(
                f"coupling, q-point {q}" + (f" of {total}" if total else ""),
                "coupling",
                min(1.0, (q - 1) / total) if total else None,
            )
        elif m := self._FINE_START.match(line):
            points = "q-point" if m[1] == "1" else "q-points"
            self._now = StepProgress(f"{self._fine}, {m[1]} fine {points}", self._fine, 0.0)
        elif m := self._FINE.match(line):
            q, total = int(m[1]), int(m[2])
            self._now = StepProgress(
                f"{self._fine}, fine q-point {q} of {total}", self._fine, q / total
            )
        elif self._SERTA.match(line):
            self._iteration = 0
        elif m := self._ITERATION.match(line):
            self._iteration = int(m[1])
            if self._iteration == 1 and max(self._mobility, default=0) > 1:
                # with a magnetic field EPW solves the equation once more
                self._field = True
                self._mobility, self._change = {}, {}
        elif self._iteration is not None:
            self._feed_mobility(self._iteration, line)

    def _feed_mobility(self, iteration: int, line: str) -> None:
        if m := self._ROW.match(line):
            t = float(m[1])
            if self._temperature is None:
                self._temperature = t  # the first temperature stands for all
            self._diagonal = [_float(m[2])] if t == self._temperature else []
        elif self._diagonal and (m := self._MORE.match(line)):
            self._diagonal.append(_float(m[len(self._diagonal) + 2]))
            if len(self._diagonal) == 3:
                self._mobility[iteration] = sum(self._diagonal) / 3
                self._diagonal = []
        elif m := self._CHANGE.match(line):
            self._change[iteration] = _float(m[1])

    def _gap_progress(self) -> StepProgress:
        assert self._gap_at is not None
        number, temperature = self._gap_at
        total = self._temperatures
        series = []
        if self._gap:
            title, label = f"Gap at {temperature:.4g} K", "Gap (meV)"
            series.append(Series("gap", title, "Iteration", label, *_columns(self._gap)))
        if self._gaps:
            ts = sorted(self._gaps)
            values = tuple(self._gaps[t] for t in ts)
            series.append(
                Series("gaps", "Gap against temperature", "Temperature (K)", "Gap (meV)",
                       tuple(ts), values)
            )  # fmt: skip
        text = f"Eliashberg equations at {temperature:.4g} K"
        if self._gap:
            last = max(self._gap)
            text += f", iteration {last}: gap {self._gap[last]:.4g} meV"
        # each temperature needs more iterations than the one below: no share of the step
        text += f" ({number} of {total} temperatures)" if total else ""
        return StepProgress(text, series=tuple(series))

    def progress(self) -> StepProgress:
        if self._gap_at is not None:
            return self._gap_progress()
        if self._eigenvalues:
            ts = tuple(sorted(self._eigenvalues))
            values = tuple(self._eigenvalues[t] for t in ts)
            return StepProgress(
                f"linearized Eliashberg equation: eigenvalue {values[-1]:.4g} at {ts[-1]:.4g} K",
                series=(
                    Series("eigenvalues", "Largest eigenvalue (1 at Tc)", "Temperature (K)",
                           "Eigenvalue", ts, values),
                ),
            )  # fmt: skip
        if not self._mobility:
            # the spread stays in view while the coupling is computed
            spread = self._wannier.progress().series
            return dataclasses.replace(self._now, series=spread)
        last = max(self._mobility)
        what = f"Boltzmann equation, iteration {last}" if last else "relaxation time approximation"
        what += " with a magnetic field" if self._field else ""
        title = f"Mobility at {self._temperature:g} K"
        label = "Mobility (cm²/Vs)"
        series = [
            Series("mobility", title, "Iteration", label, *_columns(self._mobility)),
        ]
        if self._change:
            columns = _columns(self._change)
            title, label = "Largest change", "Change (cm²/Vs)"
            series.append(Series("change", title, "Iteration", label, *columns, log=True))
        text = f"{what}: {self._mobility[last]:.4g} cm²/Vs at {self._temperature:g} K"
        return StepProgress(text, series=tuple(series))


class YamboParser(StepParser):
    """yambo, ypp and p2y: the section they are in, and the bar with their own estimate."""

    _LINE = re.compile(r"^\s*<[^>]*>\s*(?:P\d+\S*:\s*)?(.*?)\s*$")
    _SECTION = re.compile(r"^\[\d+(?:\.\d+)?\]\s+(.*)$")
    _BAR = re.compile(r"^(.*?)\s*\|[# ]*\|\s*\[\s*(\d+)%\]\s*(\S+)\(E\)\s+(\S+)\(X\)")

    def __init__(self) -> None:
        self._section = ""
        self._bar: StepProgress | None = None

    def feed(self, line: str) -> None:
        if not (m := self._LINE.match(line)):
            return
        body = m[1]
        if m := self._SECTION.match(body):
            self._section, self._bar = m[1], None
        elif m := self._BAR.match(body):
            percent = int(m[2])
            if percent >= 100:
                self._bar = None
                return
            elapsed, expected = _yambo_seconds(m[3]), _yambo_seconds(m[4])
            left = max(0.0, expected - elapsed) if elapsed and expected else None
            name = m[1] if m[1] != self._section else ""
            text = ": ".join(t for t in (self._section, name) if t) + f", {percent} %"
            self._bar = StepProgress(text, m[1], percent / 100, left)

    def progress(self) -> StepProgress:
        return self._bar or StepProgress(self._section)


class HubbardParser(StepParser):
    """hp.x: the perturbed atom, its q-point and the iteration."""

    _ATOMS = re.compile(r"^\s*List of\s*(\d+) atoms which will be")
    _ATOM = re.compile(r"PERTURBED ATOM #\s*(\d+)")
    _COUNT = re.compile(r"\(\s*(\d+)\s*q-points\s*\)")
    _Q = re.compile(r"^\s*Calculation for q #\s*(\d+)")
    _ITER = re.compile(r"^\s*atom #\s*\d+\s+q point #\s*\d+\s+iter #\s*(\d+)")

    def __init__(self) -> None:
        self._atoms = 1
        self._atom = 0  # how many were started
        self._site = ""
        self._n_q: int | None = None
        self._q: int | None = None
        self._iteration = ""

    def feed(self, line: str) -> None:
        if m := self._ATOMS.match(line):
            self._atoms = int(m[1])
        elif m := self._ATOM.search(line):
            self._atom, self._site, self._q = self._atom + 1, m[1], None
        elif m := self._COUNT.search(line):
            self._n_q = int(m[1])
        elif m := self._Q.match(line):
            self._q, self._iteration = int(m[1]), ""
        elif m := self._ITER.match(line):
            self._iteration = m[1]

    def progress(self) -> StepProgress:
        if self._q is None:
            return StepProgress(f"atom {self._site}" if self._site else "")
        text = f"atom {self._site}, " if self._atoms > 1 else ""
        text += f"q-point {self._q}" + (f" of {self._n_q}" if self._n_q else "")
        text += f", iteration {self._iteration}" if self._iteration else ""
        fraction = None
        if self._n_q:
            done = max(0, self._atom - 1) + (self._q - 1) / self._n_q
            fraction = min(1.0, done / self._atoms)
        return StepProgress(text, fraction=fraction)


class LanczosParser(StepParser):
    """turbo_lanczos.x (three polarizations) and turbo_eels.x (one)."""

    _TOTAL = re.compile(r"^\s*Number of Lanczos iterations =\s*(\d+)")
    _ITER = re.compile(r"^\s*Lanczos iteration:\s*(\d+)\s+Pol:\s*(\d)")

    def __init__(self, polarizations: int) -> None:
        self._polarizations = polarizations
        self._total: int | None = None
        self._at: tuple[int, int] | None = None

    def feed(self, line: str) -> None:
        if m := self._TOTAL.match(line):
            self._total = int(m[1])
        elif m := self._ITER.match(line):
            self._at = int(m[1]), int(m[2])

    def progress(self) -> StepProgress:
        if self._at is None:
            return StepProgress()
        i, pol = self._at
        text = f"Lanczos iteration {i}" + (f" of {self._total}" if self._total else "")
        if self._polarizations > 1:
            text += f", polarization {pol} of {self._polarizations}"
        fraction = None
        if self._total:
            fraction = min(1.0, (pol - 1 + (i - 1) / self._total) / self._polarizations)
        return StepProgress(text, fraction=fraction)


def step_parser(program: str, step_dir: Path | None = None) -> StepParser | None:
    """The parser for a program's output; None for programs that finish in seconds.
    ``step_dir`` holds the step's input, which names totals that the output leaves out."""
    if program in PW_PROGRAMS:
        return KPointParser()
    if program == "ph.x":
        return PhononParser(_input_value(step_dir, "ph.in", "tr2_ph"))
    if program == "neb.x":
        return NebParser()
    if program == "wannier90.x":
        return WannierParser()
    if program == "epw.x":
        mesh = [_input_value(step_dir, "epw.in", f"nq{i}") for i in (1, 2, 3)]
        total = 1
        for n in mesh:
            total *= int(n or 0)
        temperatures = _input_value(step_dir, "epw.in", "nstemp")
        solver = _input_value(step_dir, "epw.in", "wscut") is not None
        if _has_flag(step_dir, "epw.in", "eliashberg"):
            count = int(temperatures) if temperatures and solver else None
            return EpwParser(total or None, count, "Eliashberg function")
        return EpwParser(total or None)
    if program in ("yambo", "ypp", "p2y"):
        return YamboParser()
    if program == "hp.x":
        return HubbardParser()
    if program in ("turbo_lanczos.x", "turbo_eels.x"):
        return LanczosParser(3 if program == "turbo_lanczos.x" else 1)
    return None


def read_progress(program: str, paths: Iterable[Path], step_dir: Path | None) -> StepProgress:
    """The progress that the files of a step show (read whole)."""
    parser = step_parser(program, step_dir)
    if parser is None:
        return StepProgress()
    for path in paths:
        if path.exists():
            for line in path.read_text(errors="replace").splitlines():
                parser.feed(line)
    return parser.progress()


# ====================================================================== time left
@dataclass
class TimeLeft:
    """Seconds until a step (or its present stage) is done, from how fast its fraction grows.
    ``started``: when the step began, if its fraction began at 0 then (not a resumed step)."""

    started: float | None = None
    _stage: str | None = None
    _first: tuple[float, float] = (0.0, 0.0)  # time and fraction
    _last: tuple[float, float] = (0.0, 0.0)
    _own: tuple[float, StepProgress] | None = field(default=None, repr=False)

    def update(self, progress: StepProgress, now: float) -> float | None:
        """The estimate at ``now``; None while there is too little to base one on, or when the
        last piece takes longer than the earlier ones did."""
        if progress.remaining_s is not None:
            if self._own is None or self._own[1] != progress:
                self._own = now, progress
            left = progress.remaining_s - (now - self._own[0])
            return left if left >= 0 else None
        fraction = progress.fraction
        if fraction is None:
            return None
        if progress.stage != self._stage or fraction < self._last[1]:
            whole = not progress.stage and self._stage is None
            if whole and fraction > 0 and self.started is not None:
                self._first = self.started, 0.0  # watched from the middle of the step
            else:
                self._first = now, fraction
            self._stage, self._last = progress.stage, (now, fraction)
        elif fraction > self._last[1]:
            self._last = now, fraction
        t0, f0 = self._first
        t1, f1 = self._last
        if f1 - f0 < MIN_FRACTION or t1 - t0 < MIN_SECONDS:
            return None
        left = (1 - f1) * (t1 - t0) / (f1 - f0) - (now - t1)
        return left if left >= 0 else None


def time_left_text(seconds: float | None, stage: str = "") -> str:
    """``about 12 min left``; with a stage, ``about 12 min left in this part``."""
    if seconds is None:
        return ""
    minutes = seconds / 60
    if minutes < 1:
        text = "less than a minute left"
    elif minutes < 90:
        text = f"about {round(minutes)} min left"
    else:
        text = f"about {round(minutes / 60)} h left"
    return text + (" in this part" if stage else "")


# ====================================================================== messages in the output
_ERROR = re.compile(
    r"\[ERROR\]|\bError in routine\b|convergence NOT achieved|No convergence has been achieved"
    r"|^\s*Exiting\.{4,}|^\s*stopping \.\.\.|\bSegmentation fault\b|\bout of memory\b",
    re.IGNORECASE,
)
_WARNING = re.compile(r"\bwarning\b", re.IGNORECASE)


def line_level(line: str) -> Literal["error", "warning"] | None:
    """Whether a line of a program's output reports an error or a warning."""
    if _ERROR.search(line):
        return "error"
    return "warning" if _WARNING.search(line) else None


# ====================================================================== helpers
def _float(text: str) -> float:
    try:
        return float(text.replace("D", "E").replace("d", "e"))
    except ValueError:  # Fortran's asterisks
        return float("nan")


def _columns(values: dict[int, float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    keys = sorted(values)
    return tuple(float(k) for k in keys), tuple(values[k] for k in keys)


def _yambo_seconds(text: str) -> float | None:
    """``01h-02m`` or ``45s``; ``--`` is unknown."""
    parts = re.findall(r"(\d+)([dhms])", text)
    scale = {"d": 86400, "h": 3600, "m": 60, "s": 1}
    return float(sum(int(n) * scale[unit] for n, unit in parts)) if parts else None


def _has_flag(step_dir: Path | None, name: str, variable: str) -> bool:
    if step_dir is None:
        return False
    try:
        text = (step_dir / name).read_text(errors="replace")
    except OSError:
        return False
    return re.search(rf"^\s*{variable}\s*=\s*\.true\.", text, re.MULTILINE) is not None


def _input_value(step_dir: Path | None, name: str, variable: str) -> float | None:
    if step_dir is None:
        return None
    try:
        text = (step_dir / name).read_text(errors="replace")
    except OSError:
        return None
    m = re.search(rf"^\s*{variable}\s*=\s*([-+\d.eEdD]+)", text, re.MULTILINE)
    return _float(m[1]) if m else None


__all__ = [
    "EpwParser",
    "HubbardParser",
    "KPointParser",
    "LanczosParser",
    "NebParser",
    "PhononParser",
    "Series",
    "StepParser",
    "StepProgress",
    "TimeLeft",
    "WannierParser",
    "YamboParser",
    "line_level",
    "read_progress",
    "step_parser",
    "time_left_text",
]
