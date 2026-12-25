#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# Remove this installation of PWGui. Projects, settings and pseudopotentials stay.
set -eu
prefix=$(cd "$(dirname "$0")" && pwd -P)
yes=no
[ "${1:-}" = "--yes" ] && yes=yes

# Only ever a folder that the installer made.
if [ ! -f "$prefix/share/pwgui/bundle.toml" ] || [ ! -d "$prefix/conda-meta" ]; then
    echo "error: $prefix is not an installation of PWGui; nothing was removed." >&2
    exit 1
fi

# Calculations go on when the window is closed: do not take their programs away.
running=""
for exe in /proc/[0-9]*/exe; do
    target=$(readlink "$exe" 2> /dev/null) || continue
    case "$target" in
        "$prefix"/*) running="$running $(basename "$(dirname "$exe")")" ;;
    esac
done
if [ -n "$running" ]; then
    echo "error: PWGui or its calculations are still running (processes$running)." >&2
    echo "Close PWGui, wait for the calculations or cancel them, then try again." >&2
    exit 1
fi

if [ "$yes" = no ]; then
    echo "This removes PWGui and everything in $prefix"
    echo "Projects, settings and pseudopotentials outside this folder stay."
    printf "Remove it? [y/N] "
    read -r answer || answer=n
    case "$answer" in
        y | Y | yes) ;;
        *) echo "Nothing was removed."; exit 0 ;;
    esac
fi

entry="${XDG_DATA_HOME:-$HOME/.local/share}/applications/pwgui.desktop"
if [ -f "$entry" ] && grep -qF "Exec=\"$prefix/bin/pwgui-gui\"" "$entry"; then
    rm -f "$entry"
fi
cd /
rm -rf "$prefix"
echo "PWGui was removed."
