#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Try an installer on a clean system: install it offline, run silicon through every code it
# brings, remove it.
#
#   podman run --rm --network none -v DIR:/pkg:ro,z -v PSEUDOS:/pseudo:ro,z ubuntu:24.04 \
#       bash /pkg/test_installer.sh /pkg/PWGui-VERSION-Linux-x86_64.sh /pseudo
#
# PSEUDOS is made by tools/fetch_test_pseudos.py.
set -euo pipefail
installer=$1
pseudos=$2
export HOME=${TEST_HOME:-/root/user}
mkdir -p "$HOME"
cd "$HOME"
prefix="$HOME/PWGui"

step() { printf '\n== %s\n' "$1"; }

step "Install (no network)"
bash "$installer" -b -p "$prefix" > install.log 2>&1 || { tail -30 install.log; exit 1; }
tail -4 install.log
du -sh "$prefix"
pwgui="$prefix/bin/pwgui"
test -f "$HOME/.local/share/applications/pwgui.desktop"
test -s "$prefix/share/pwgui/THIRD-PARTY.txt"

step "Programs"
"$pwgui" codes | tee codes.txt
"$pwgui" config show
if grep -qi "not found" codes.txt; then echo "error: a code is missing"; exit 1; fi

if command -v ssh; then echo "note: this system has ssh; the test is stricter without it"; fi

step "Silicon"
"$pwgui" config set pseudos.dirs "$pseudos" > /dev/null
cat > si.cif <<'EOF'
data_Si
_cell_length_a 3.8396
_cell_length_b 3.8396
_cell_length_c 3.8396
_cell_angle_alpha 60
_cell_angle_beta 60
_cell_angle_gamma 60
_space_group_name_H-M_alt 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Si1 Si 0.00 0.00 0.00
Si2 Si 0.25 0.25 0.25
EOF
# as root in a container Open MPI wants to be asked twice; not part of the product
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export PRTE_MCA_hwloc_default_binding_policy=none OMPI_MCA_hwloc_base_binding_policy=none
cat > h2.xyz <<'EOF'
2
Lattice="7 0 0 0 7 0 0 0 7" Properties=species:S:1:pos:R:3 pbc="F F F"
H 3.13 3.5 3.5
H 3.87 3.5 3.5
EOF
"$pwgui" build primitive si.cif si.xyz  # pw.x sees the symmetry only in this orientation
silicon="--insulator --pseudo Si=Si.pz-vbc.UPF --functional PZ --set system.ecutwfc=20"
run() { # name, structure, options of `pwgui run`
    local name=$1 structure=$2 start=$SECONDS
    shift 2
    step "$name"
    "$pwgui" run "$structure" "run-$name" "$@" --np 2 -q > "$name.log" 2>&1 || { tail -40 "$name.log"; exit 1; }
    tail -3 "$name.log"
    echo "$name: $((SECONDS - start)) s"
}
for check in ${CHECKS:-bands wannier bader transport gw phonons solvation}; do
    case "$check" in
        bands) run bands si.xyz $silicon --properties bands,dos ;;
        gw) run gw si.xyz $silicon --properties gw --gw-kspacing 0.7 --gw-bands 14 --gw-block 3 ;;
        phonons) run phonons si.xyz $silicon --properties phonons --phonon-qspacing 1.2 ;;
        solvation)
            run solvation h2.xyz --insulator --precision low --properties solvation \
                --pseudo H=H.pbe-kjpaw_psl.1.0.0.UPF
            ;;
        *) run "$check" si.xyz $silicon --properties "$check" ;;
    esac
done

step "The window opens"
QT_QPA_PLATFORM=offscreen PWGUI_NO_3D=1 "$prefix/bin/python" - <<'EOF'
from PySide6.QtWidgets import QApplication
from pwgui.gui.main_window import MainWindow
app = QApplication([])
window = MainWindow()
window.show()
app.processEvents()
print("window:", window.windowTitle())
EOF

step "Uninstall"
"$prefix/uninstall.sh" --yes
test ! -e "$prefix"
test ! -e "$HOME/.local/share/applications/pwgui.desktop"
echo "all checks passed"
