#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Build QE's pw.x with Environ (implicit solvation) for the installer: conda-forge has no package.
#
#   conda create -n environ-build -c conda-forge openmpi=5 openmpi-mpifort openmpi-mpicc \
#       gfortran_linux-64 gcc_linux-64 make patch m4 fftw "blas-devel=*=*openblas" patchelf
#   conda activate environ-build && packaging/build_environ.sh WORK OUT
#
# WORK gets the sources; OUT/bin/pw.x is for `build_installer.py --environ OUT`. It uses the MPI and
# mathematics libraries of the installation it goes into (three folders up, then lib/).
set -euo pipefail
QE_TAG=qe-7.6
ENVIRON_TAG=v3.1.1
QE_URL=https://gitlab.com/QEF/q-e.git
ENVIRON_URL=https://github.com/environ-developers/Environ.git
work=$(mkdir -p "$1" && cd "$1" && pwd)
out=$(mkdir -p "$2" && cd "$2" && pwd)
jobs=${JOBS:-2}
: "${CONDA_PREFIX:?activate the build environment first}"

[ -d "$work/q-e" ] || git clone -q --depth 1 -b "$QE_TAG" "$QE_URL" "$work/q-e"
[ -d "$work/Environ" ] || git clone -q --depth 1 -b "$ENVIRON_TAG" "$ENVIRON_URL" "$work/Environ"

# No -march=native: the program runs on other computers.
export FC=mpifort F90=gfortran F77=gfortran MPIF90=mpifort CC=mpicc
export FFLAGS="-O2 -fallow-argument-mismatch -I$CONDA_PREFIX/include" CFLAGS="-O2"
# -no-pie: some of QE's libraries (MBD) are compiled without position-independent code.
export LDFLAGS="-no-pie -L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib"
export BLAS_LIBS="-L$CONDA_PREFIX/lib -lblas" LAPACK_LIBS="-L$CONDA_PREFIX/lib -llapack -lblas"
export FFT_LIBS="-L$CONDA_PREFIX/lib -lfftw3" FFTW_INCLUDE="$CONDA_PREFIX/include"

cd "$work/Environ"
./configure --with-qe="$work/q-e"
make -j1 compile-util compile-fft compile-src  # its libraries; not its test program
cd "$work/q-e"
./configure --with-environ="$work/Environ" --with-scalapack=no
make -j"$jobs" pw

mkdir -p "$out/bin"
cp -L "$work/q-e/bin/pw.x" "$out/bin/pw.x"
patchelf --set-rpath '$ORIGIN/../../../lib' "$out/bin/pw.x"
grep -q "Environ Setup Summary" "$out/bin/pw.x" || {
    echo "error: this pw.x was built without Environ" >&2
    exit 1
}
cat > "$out/THIRD-PARTY-extra.txt" <<EOF
Quantum ESPRESSO ${QE_TAG#qe-} with Environ ${ENVIRON_TAG#v} (opt/environ/bin/pw.x): GPL-2.0-or-later
    $QE_URL (tag $QE_TAG)
    $ENVIRON_URL (tag $ENVIRON_TAG)
    built by packaging/build_environ.sh of PWGui
EOF
echo "built $out/bin/pw.x"
