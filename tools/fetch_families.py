# SPDX-License-Identifier: GPL-3.0-or-later
"""Vendor the SSSP family metadata (filename, md5, recommended cutoffs per element).

Usage::

    python tools/fetch_families.py            # SSSP 1.3.0: PBE and PBEsol, efficiency and precision

Writes ``src/pwgui/core/qe/family_data/sssp-<version>/`` with the metadata JSON files from the
Materials Cloud Archive (byte-identical; CC BY 4.0, see SOURCE.txt) checked against the md5s the
archive lists. Only metadata is vendored, never pseudopotential files.

PseudoDojo metadata is not vendored: its ``djrepo`` files carry no explicit licence, so PWGui
downloads them at run time (``pwgui pseudo families --fetch``) with pinned sha256 checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "src" / "pwgui" / "core" / "qe" / "family_data"
#: the SSSP record (all versions live in its latest Materials Cloud Archive version)
RECORD = "rcyfm-68h65"
DOI = "10.24435/materialscloud:f3-ym"
API = "https://archive.materialscloud.org/api/records/{record}/files"
VERSION = "1.3.0"
CONFIGURATIONS = ("PBE_efficiency", "PBE_precision", "PBEsol_efficiency", "PBEsol_precision")


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "pwgui-fetch-families"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data: bytes = response.read()
    return data


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", default=VERSION, help=f"SSSP version (default {VERSION})")
    args = parser.parse_args(argv)
    base = API.format(record=RECORD)
    listing = json.loads(fetch(base))
    md5s = {e["key"]: str(e.get("checksum", "")).removeprefix("md5:") for e in listing["entries"]}
    out = DATA / f"sssp-{args.version}"
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        f"SSSP {args.version} family metadata (filename, md5, recommended cutoffs per element)",
        "Source: G. Prandini, A. Marrazzo, I. E. Castelli, N. Mounet, E. Passaro, J. Yu,",
        "        N. Marzari, A Standard Solid State Pseudopotentials (SSSP) library",
        "        optimized for precision and efficiency, Materials Cloud Archive, doi:" + DOI,
        "        (npj Comput. Mater. 4, 72 (2018), doi:10.1038/s41524-018-0127-2)",
        "License: Creative Commons Attribution 4.0 International (CC BY 4.0),",
        "         https://creativecommons.org/licenses/by/4.0/; files are unmodified copies.",
        "         The pseudopotential files themselves are not included.",
        f"Fetched: {datetime.now(UTC).date().isoformat()} by tools/fetch_families.py",
        "",
    ]
    for configuration in CONFIGURATIONS:
        name = f"SSSP_{args.version}_{configuration}.json"
        if name not in md5s:
            raise SystemExit(f"{name} is not in the archive record {RECORD}")
        data = fetch(f"{base}/{name}/content")
        digest = hashlib.md5(data).hexdigest()
        if digest != md5s[name]:
            raise SystemExit(f"{name}: md5 {digest} differs from the archive's {md5s[name]}")
        json.loads(data)  # must parse
        (out / name).write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        lines.append(f"{name}  md5={digest}  sha256={sha}  {base}/{name}/content")
        print(f"wrote {out / name}")
    (out / "SOURCE.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
