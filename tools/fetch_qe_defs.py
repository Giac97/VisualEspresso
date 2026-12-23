# SPDX-License-Identifier: GPL-3.0-or-later
"""Vendor Quantum ESPRESSO's helpdoc input definitions (.def files) for one QE release.

Usage::

    python tools/fetch_qe_defs.py qe-7.5          # git tag in https://gitlab.com/QEF/q-e

Writes ``src/pwgui/core/qe/schema/defs/qe-<version>/`` with the .def files (byte-identical to
upstream, GPL like QE) and a SOURCE.txt file recording tag, URLs and sha256 checksums. Then run
``python tools/build_schema.py`` to regenerate the JSON schemas.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFS = ROOT / "src" / "pwgui" / "core" / "qe" / "schema" / "defs"
BASE = "https://gitlab.com/QEF/q-e/-/raw/{tag}/{path}"

#: program key -> path of its .def file in the QE repository
FILES = {
    "pw": "PW/Doc/INPUT_PW.def",
    "ph": "PHonon/Doc/INPUT_PH.def",
    "pp": "PP/Doc/INPUT_PP.def",
    "bands": "PP/Doc/INPUT_BANDS.def",
    "dos": "PP/Doc/INPUT_DOS.def",
    "projwfc": "PP/Doc/INPUT_PROJWFC.def",
    "hp": "HP/Doc/INPUT_HP.def",
    "pw2wannier90": "PP/Doc/INPUT_pw2wannier90.def",
    "q2r": "PHonon/Doc/INPUT_Q2R.def",
    "matdyn": "PHonon/Doc/INPUT_MATDYN.def",
    "neb": "NEB/Doc/INPUT_NEB.def",
}


def version_from_tag(tag: str) -> str:
    if not tag.startswith("qe-"):
        raise SystemExit(f"expected a QE release tag like 'qe-7.5', got {tag!r}")
    return tag.removeprefix("qe-")


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "pwgui-fetch-defs"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data: bytes = response.read()
    return data


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tag", help="QE git tag, e.g. qe-7.5")
    args = parser.parse_args(argv)
    version = version_from_tag(args.tag)
    out = DEFS / f"qe-{version}"
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        f"Quantum ESPRESSO input definitions for QE {version}",
        f"Tag: {args.tag}",
        f"Fetched: {datetime.now(UTC).date().isoformat()}",
        "License: GNU GPL (same as Quantum ESPRESSO); files are unmodified upstream copies.",
        "",
    ]
    for key, path in FILES.items():
        url = BASE.format(tag=args.tag, path=path)
        data = fetch(url)
        name = Path(path).name
        (out / name).write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        lines.append(f"{key}  {name}  sha256={digest}  {url}")
        print(f"{name}: {len(data)} bytes")
    (out / "SOURCE.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
