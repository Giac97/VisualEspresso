#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-or-later
"""Download the pseudopotentials the integration tests (``pytest -m qe``) use, checked by sha256.

    python tools/fetch_test_pseudos.py DIR
    PWGUI_TEST_PSEUDO_DIR=DIR pytest -m qe

The files are third-party (pslibrary, from the Quantum ESPRESSO pseudopotential site) and are never
committed to this repository.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://pseudopotentials.quantum-espresso.org/upf_files/"
#: file name → sha256 (pinned 2026-12-15)
FILES = {
    "Si.pbe-n-kjpaw_psl.1.0.0.UPF": (
        "8f630aadb55097e3b456a4a7c49b0aabafb5c4b8ef586ff15fe247f98361d39e"
    ),
    "Fe.pbe-spn-kjpaw_psl.0.2.1.UPF": (
        "9bd9be733c96fa58b1b3ae483036107f9cd2ad7f0301c0ec627472293734590b"
    ),
    #: pinned 2026-12-16 (M2 WP10: the Al(111) work function)
    "Al.pbe-n-kjpaw_psl.1.0.0.UPF": (
        "450c947cbbf30c33a5a77685bbe9a270947816f8a93837c02c749d0ee4e3ab4a"
    ),
    #: pinned 2026-12-16 (M3 WP9: Pt(111) with O)
    "Pt.pbe-n-kjpaw_psl.1.0.0.UPF": (
        "9428c97d57d459481728457f576689163d965b359f85a8b811d76099f85f4d48"
    ),
    "O.pbe-n-kjpaw_psl.1.0.0.UPF": (
        "6d4f573d1f5d8fab1d334ed76fefbac21fdbb2c406af7f85ab8c6aab0e84ccc0"
    ),
    #: pinned 2026-12-23 (M5 WP12): norm-conserving Si for epsilon.x, Wannier90, TDDFPT and
    #: BoltzTraP2 (LDA, the file of QE's own examples); Na and Cl PAW for the Bader test
    "Si.pz-vbc.UPF": "e8d933754cd51c6bb4b2a809151f89e0647e53d878bab88d26e1b5a5d68d5217",
    "Na.pbe-spn-kjpaw_psl.1.0.0.UPF": (
        "2ef613181778bf298af56327b0ac4ee4c85a8714d7c2967cb3e7e250e3a3404f"
    ),
    "Cl.pbe-n-kjpaw_psl.1.0.0.UPF": (
        "74008956dde5d235330a1561c180273fc78996eed51dca09039362f89a0988ab"
    ),
    #: pinned 2026-12-23 (M6 WP5): H + H2 for neb.x
    "H.pbe-kjpaw_psl.1.0.0.UPF": (
        "dd48be99c7a91c4163ed123cdac938af189a9f62f382c41e3f664d00a586839d"
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    failures = 0
    for name, digest in FILES.items():
        target = dest / name
        if target.exists() and sha256(target) == digest:
            print(f"ok      {name} (already there)")
            continue
        tmp = target.with_suffix(".part")
        request = urllib.request.Request(BASE + name, headers={"User-Agent": "pwgui-tests"})
        with urllib.request.urlopen(request, timeout=60) as response, tmp.open("wb") as out:
            out.write(response.read())
        actual = sha256(tmp)
        if actual != digest:
            tmp.unlink()
            print(f"error   {name}: sha256 {actual}, expected {digest}", file=sys.stderr)
            failures += 1
            continue
        tmp.replace(target)
        print(f"fetched {name}")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dest", type=Path, help="directory for the files")
    return fetch(parser.parse_args(argv).dest)


if __name__ == "__main__":
    sys.exit(main())
