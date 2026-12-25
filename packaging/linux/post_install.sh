#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# Run by the installer, in the new installation ($PREFIX), without network access.
set -eu
share="$PREFIX/share/pwgui"

"$PREFIX/bin/python" -m pip install --quiet --no-index --no-deps --no-warn-script-location \
    --disable-pip-version-check "$share"/pwgui-*.whl
rm -f "$share"/pwgui-*.whl
chmod +x "$PREFIX/uninstall.sh"
if [ -d "$PREFIX/opt/environ/bin" ]; then chmod +x "$PREFIX"/opt/environ/bin/*; fi

# Yambo's Open MPI 4 looks for ssh even to start processes on this computer, and stops without it.
# The bundled programs only ever run on one computer.
printf '\n# set by the installer of PWGui: one computer, no ssh\nplm = isolated\n' \
    >> "$PREFIX/envs/yambo/etc/openmpi-mca-params.conf"

# Licence texts of everything installed: the packages are deleted after this script.
"$PREFIX/bin/python" -I "$share/collect_licenses.py" "$PREFIX"

# Menu entry of this user. Quoted as the Desktop Entry Specification wants it.
apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$apps"
cat > "$apps/pwgui.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=PWGui
GenericName=Quantum ESPRESSO
Comment=Build structures, run Quantum ESPRESSO and analyse the results
Exec="$PREFIX/bin/pwgui-gui"
Icon=$share/pwgui.svg
Terminal=false
Categories=Science;Chemistry;Physics;
StartupWMClass=pwgui
EOF
if command -v update-desktop-database > /dev/null 2>&1; then
    update-desktop-database "$apps" > /dev/null 2>&1 || true
fi

echo
echo "PWGui is installed. Start it from the applications menu, or with"
echo "  $PREFIX/bin/pwgui-gui"
echo "To remove it: $PREFIX/uninstall.sh"
