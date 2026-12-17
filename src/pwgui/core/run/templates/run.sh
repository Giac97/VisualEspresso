#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# pw.x input deck "${name}", exported by PWGui ${pwgui_version} on ${date}.
#
#   bash run.sh
#
# The defaults below are the settings of the machine that exported the deck. Override them for
# another machine, e.g.:   PW=pw.x MPIRUN=mpirun NP=8 NK=2 bash run.sh
set -euo pipefail
cd "$$(dirname "$$0")"

PW=$${PW:-${pw}}
if ! command -v "$$PW" > /dev/null 2>&1; then
    echo "run.sh: pw.x not found ($$PW): set PW to its path, e.g. PW=/opt/qe/bin/pw.x" >&2
    exit 1
fi
MPIRUN=$${MPIRUN:-${mpirun}}
NP=$${NP:-${nprocs}}
NK=$${NK:-${npool}}
export OMP_NUM_THREADS=$${OMP_NUM_THREADS:-${omp_threads}}

pools=""
if [ "$$NK" -gt 1 ]; then pools="-nk $$NK"; fi
rm -f CRASH
status=0
if [ "$$NP" -gt 1 ]; then
    # MPI launchers find their helpers (Open MPI's prterun, MPICH's hydra_pmi_proxy) on PATH:
    # put the launcher's own directory first so they match it.
    case "$$MPIRUN" in */*) PATH="$$(dirname "$$MPIRUN"):$$PATH"; export PATH ;; esac
    # shellcheck disable=SC2086
    "$$MPIRUN" -np "$$NP" "$$PW" $$pools -in pw.in > pw.out || status=$$?
else
    # shellcheck disable=SC2086
    "$$PW" $$pools -in pw.in > pw.out || status=$$?
fi

if [ "$$status" -eq 0 ] && grep -q "JOB DONE" pw.out && [ ! -e CRASH ]; then
    echo "pw.x finished; output in pw.out"
else
    echo "pw.x did not finish normally (exit status $$status): see pw.out and CRASH" >&2
    exit 1
fi
