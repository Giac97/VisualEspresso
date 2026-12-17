#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Workflow deck "${name}", exported by PWGui ${pwgui_version} on ${date}.
#
#   bash run.sh
#
# Runs the steps in order, each in steps/<name>/. A step whose parent failed is skipped; the
# other branches still run. The defaults below are the settings of the machine that exported the
# deck. Override them for another machine, e.g.:   BIN=/opt/qe/bin MPIRUN=mpirun NP=8 bash run.sh
# (BIN sets every program's directory; PW, DOS, PROJWFC and PP set one program each.)
set -uo pipefail
cd "$$(dirname "$$0")"

${programs}
MPIRUN=$${MPIRUN:-${mpirun}}
NPFLAG=$${NPFLAG:--np}   # srun: NPFLAG=-n
NP=$${NP:-${nprocs}}
NK=$${NK:-${npool}}
export OMP_NUM_THREADS=$${OMP_NUM_THREADS:-${omp_threads}}

pools=""
if [ "$$NK" -gt 1 ]; then pools="-nk $$NK"; fi
if [ "$$NP" -gt 1 ]; then
    # MPI launchers find their helpers (Open MPI's prterun, MPICH's hydra_pmi_proxy) on PATH:
    # put the launcher's own directory first so they match it.
    case "$$MPIRUN" in */*) PATH="$$(dirname "$$MPIRUN"):$$PATH"; export PATH ;; esac
fi

# run_step NAME PROGRAM OUTPUT PARALLEL POOLS MARKER LOG FAILURE [ARGS...]: run one step in
# steps/NAME. PARALLEL=1: on the MPI ranks; POOLS=1: with -nk. The step succeeded when the
# program exited 0, wrote no FAILURE file (a glob; empty: none) and printed MARKER (empty: not
# checked) into LOG (a glob; empty: OUTPUT).
run_step() {
    local name=$$1 exe=$$2 output=$$3 parallel=$$4 usepools=$$5 marker=$$6 log=$$7 failure=$$8
    local status=0 p="" logfile
    shift 8
    echo "step $$name: running $$(basename "$$exe")"
    # shellcheck disable=SC2086
    if [ -n "$$failure" ]; then (cd "steps/$$name" && rm -f -- $$failure); fi
    if [ "$$usepools" = 1 ]; then p=$$pools; fi
    if [ "$$parallel" = 1 ] && [ "$$NP" -gt 1 ]; then
        # shellcheck disable=SC2086
        (cd "steps/$$name" && "$$MPIRUN" "$$NPFLAG" "$$NP" "$$exe" $$p "$$@" > "$$output") \
            || status=$$?
    else
        (cd "steps/$$name" && "$$exe" "$$@" > "$$output") || status=$$?
    fi
    logfile="steps/$$name/$$output"
    # shellcheck disable=SC2012,SC2086
    if [ -n "$$log" ]; then logfile=$$(ls -t "steps/$$name/"$$log 2> /dev/null | head -n 1); fi
    # shellcheck disable=SC2086
    if [ "$$status" -eq 0 ] \
        && { [ -z "$$failure" ] || ! (cd "steps/$$name" && ls $$failure > /dev/null 2>&1); } \
        && { [ -z "$$marker" ] || grep -qF "$$marker" "$$logfile" 2> /dev/null; }; then
        echo "step $$name: done"
        return 0
    fi
    echo "step $$name: failed (exit status $$status): see steps/$$name/$$output" >&2
    return 1
}

# copy_outdir FROM TO OUTDIR: a bands or nscf run starts from a copy of its parent's outdir,
# without the wavefunctions (it overwrites them; other branches still read the parent's).
copy_outdir() {
    rm -rf "steps/$$2/$$3"
    cp -r "steps/$$1/$$3" "steps/$$2/$$3" || return 1
    find "steps/$$2/$$3" \( -name '*.wfc*' -o -name 'wfc*.dat' -o -name 'wfc*.hdf5' \
        -o -name '*.mix*' \) -delete
}

# skip NAME PARENT
skip() {
    echo "step $$1: skipped ($$2 did not finish)" >&2
}

failed=0
${steps}
if [ "$$failed" -eq 0 ]; then
    echo "all steps finished"
else
    echo "some steps failed or were skipped" >&2
    exit 1
fi
