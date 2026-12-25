# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep the licence texts of an installation's packages, and list where their sources are.

Run by the installer in the new installation: ``python -I collect_licenses.py PREFIX``. It reads
the unpacked packages in ``PREFIX/pkgs`` and writes ``PREFIX/share/pwgui/licenses/<package>/`` and
``PREFIX/share/pwgui/THIRD-PARTY.txt``.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

_URL = re.compile(r"^\s*-?\s*(?:url|git_url):\s*(\S+)", re.MULTILINE)


def sources(recipe: Path) -> list[str]:
    """The source addresses in a package's rendered recipe."""
    for name in ("meta.yaml", "rendered_recipe.yaml", "recipe.yaml"):
        path = recipe / name
        if path.is_file():
            return list(dict.fromkeys(_URL.findall(path.read_text(errors="replace"))))
    return []


def main(prefix: Path) -> int:
    share = prefix / "share" / "pwgui"
    target = share / "licenses"
    entries = []
    for index in sorted((prefix / "pkgs").glob("*/info/index.json")):
        info = index.parent
        data = json.loads(index.read_text())
        name = f"{data['name']}-{data['version']}"
        if (info / "licenses").is_dir():
            shutil.copytree(info / "licenses", target / name, dirs_exist_ok=True)
        lines = [f"{data['name']} {data['version']}: {data.get('license') or 'see its files'}"]
        lines += [f"    {url}" for url in sources(info / "recipe")[:3]]
        entries.append("\n".join(lines))
    head = (
        "Programs and libraries installed with PWGui, their licences and sources.\n"
        "Licence texts: the folder 'licenses' next to this file. The packages are built by\n"
        "conda-forge (https://conda-forge.org); their build recipes are at\n"
        "https://github.com/conda-forge.\n\n"
    )
    extra = share / "THIRD-PARTY-extra.txt"
    if extra.is_file():
        entries.append(extra.read_text().rstrip())
        extra.unlink()
    (share / "THIRD-PARTY.txt").write_text(head + "\n".join(entries) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
