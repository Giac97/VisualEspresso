# SPDX-License-Identifier: GPL-3.0-or-later
"""The cluster survey: the facts M4 needs, collected in one login (M4 WP1).

``pwgui cluster survey NAME`` runs :data:`SURVEY_SCRIPT` over the profile's connection and prints
it. The user reads the answer and puts what matters into the profile; nothing is sent anywhere
else and nothing is changed on the cluster.
"""

from __future__ import annotations

from dataclasses import dataclass

from pwgui.core.remote.ssh import Connection

SURVEY_SCRIPT = r"""set +e
section() { printf '\n===== %s =====\n' "$1"; }

section host
uname -a
hostname
printf 'user=%s home=%s\n' "${USER:-?}" "$HOME"

section python (login node)
command -v python3
python3 --version 2>&1
python3 -c 'import sys; print(sys.executable); print(sys.version)' 2>&1
if command -v module >/dev/null 2>&1; then
  module avail python 2>&1 | head -30
elif [ -r /etc/profile.d/modules.sh ]; then
  . /etc/profile.d/modules.sh
  module avail python 2>&1 | head -30
else
  echo "module: not available in this shell"
fi

section PyPI from the login node
tmp=$(mktemp -d 2>/dev/null) || tmp="${TMPDIR:-/tmp}/pwgui-survey-$$"
mkdir -p "$tmp"
python3 -m pip download --no-deps --disable-pip-version-check \
  --dest "$tmp" platformdirs 2>&1 | tail -8
rm -rf "$tmp"

section Quantum ESPRESSO
command -v pw.x
if command -v module >/dev/null 2>&1; then
  module avail qe 2>&1 | head -30
fi
pw=$(command -v pw.x 2>/dev/null)
if [ -n "$pw" ]; then
  ldd "$pw" 2>/dev/null | grep -Ei 'mpi|openmpi|intel|mkl' | head -20
  # in a directory of its own: pw.x may leave CRASH or input_tmp.in where it runs
  probe=$(mktemp -d) && (cd "$probe" && "$pw" --version </dev/null 2>&1 | head -8)
  [ -n "$probe" ] && rm -rf "$probe"
  strings "$pw" 2>/dev/null | grep -m1 -E 'Program PWSCF' || true
else
  echo "pw.x: not found in the login shell's PATH"
fi

section file systems and quotas
printf 'SCRATCH=%s\nWORK=%s\nCINECA_SCRATCH=%s\nTMPDIR=%s\n' \
  "${SCRATCH:-}" "${WORK:-}" "${CINECA_SCRATCH:-}" "${TMPDIR:-}"
df -h "$HOME" 2>&1 | tail -3
for d in "${SCRATCH:-}" "${WORK:-}" "${CINECA_SCRATCH:-}"; do
  [ -n "$d" ] && df -h "$d" 2>&1 | tail -2
done
quota -s 2>&1 | head -8

section Slurm
command -v sbatch
command -v squeue
command -v sacct
squeue --version 2>&1
sacct --version 2>&1
sinfo -s 2>&1 | head -15
scontrol show config 2>&1 | grep -i -E 'KillWait|SchedulerType' | head -5
sacctmgr show assoc user="${USER:-$LOGNAME}" format=Account,Partition,QOS -P 2>&1 | head -20

section compute node python
srun -N 1 -n 1 python3 --version 2>&1 | head -8

section modules on a compute node
srun -N 1 -n 1 sh -lc 'command -v module; module avail python 2>&1 | head -10' 2>&1 | head -15

exit 0
"""


@dataclass(frozen=True)
class SurveyResult:
    """The survey's text and the exit status of the ssh command that produced it."""

    text: str
    returncode: int


def run_survey(connection: Connection, *, timeout_s: float = 300.0) -> SurveyResult:
    """Run the survey over ``connection`` and return what the cluster printed."""
    result = connection.run(SURVEY_SCRIPT, timeout_s=timeout_s)
    text = result.stdout
    if result.stderr.strip():
        text += "\n# ssh stderr\n" + result.stderr
    return SurveyResult(text, result.returncode)


__all__ = ["SURVEY_SCRIPT", "SurveyResult", "run_survey"]
