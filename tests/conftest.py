# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared fixtures. Tests never read or write the user's real PWGui configuration, cache or runs."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

DATA = Path(__file__).parent / "data"
#: per-test timeout (s) of tests marked qe; the others get pyproject's ``timeout``
QE_TIMEOUT_S = 900
#: per-test timeout (s) of tests marked cluster: queue waits and the login are the user's
CLUSTER_TIMEOUT_S = 4 * 3600


def pytest_collection_modifyitems(config, items) -> None:
    for item in items:
        if item.get_closest_marker("qe") and not item.get_closest_marker("timeout"):
            item.add_marker(pytest.mark.timeout(QE_TIMEOUT_S))
        if item.get_closest_marker("cluster") and not item.get_closest_marker("timeout"):
            item.add_marker(pytest.mark.timeout(CLUSTER_TIMEOUT_S))


@pytest.fixture(autouse=True)
def isolated_config(tmp_path_factory, monkeypatch, request):
    path = tmp_path_factory.mktemp("config") / "config.toml"
    runs = tmp_path_factory.mktemp("runs")
    monkeypatch.setenv("PWGUI_CONFIG", str(path))
    monkeypatch.setenv("PWGUI_CACHE_DIR", str(tmp_path_factory.mktemp("cache")))
    monkeypatch.setenv("PWGUI_RUNS_DIR", str(runs))
    monkeypatch.setenv("PWGUI_PSEUDO_HOME", str(tmp_path_factory.mktemp("pseudo-home")))
    for var in ("PWGUI_QE_BIN_DIR", "PWGUI_MPIRUN", "PWGUI_PSEUDO_DIRS"):
        monkeypatch.delenv(var, raising=False)
    # Tests never download: a test that needs family metadata passes or patches a fake.
    from pwgui.core.qe import families

    def no_network(url: str) -> bytes:
        raise AssertionError(f"a test tried to download {url}")

    monkeypatch.setattr(families, "_download", no_network)

    from pwgui.core.qe import family_files

    def no_network_to(url: str, path: Path, progress=None) -> None:
        raise AssertionError(f"a test tried to download {url}")

    monkeypatch.setattr(family_files, "_download_to", no_network_to)

    from pwgui.core.structure import optimade

    def no_network_search(url: str, timeout: float) -> bytes:
        raise AssertionError(f"a test tried to query {url}")

    monkeypatch.setattr(optimade, "_download", no_network_search)
    # Runs are detached (they outlive the test): stop any a test left running.
    roots = [runs]
    if "tmp_path" in request.fixturenames:
        roots.append(request.getfixturevalue("tmp_path"))  # set up now: torn down after us
    yield path
    _stop_detached_jobs(roots)


def _stop_detached_jobs(roots: list[Path]) -> None:
    from pwgui.core.run.local import attach

    for root in roots:
        for job_file in root.rglob("job.json"):
            # Remote mirrors are test fixtures here; cancelling one would call a cluster.
            from pwgui.core.remote.jobs import is_remote

            if is_remote(job_file.parent):
                continue
            job = attach(job_file.parent)
            if job is not None and not job.finished:
                job.cancel()


@pytest.fixture
def data_dir() -> Path:
    return DATA


@pytest.fixture
def post_run(tmp_path):
    """``post_run("si")`` unpacks ``tests/data/qe/post/si.tar.gz`` (real pw.x, dos.x, projwfc.x
    and pp.x 7.5 outputs from ``tools/make_post_fixtures.py``) into ``tmp_path`` and returns
    its ``steps`` directory."""
    import tarfile

    def unpack(case: str) -> Path:
        dest = tmp_path / "post" / case
        with tarfile.open(DATA / "qe" / "post" / f"{case}.tar.gz") as tar:
            tar.extractall(dest, filter="data")
        return dest / "steps"

    return unpack


@pytest.fixture
def spin_workflow():
    """``spin_workflow("hhe" | "si-soc", properties, tot_magnetization=…, pseudo_dir=…)``: the
    workflows of the ``hhe-gw`` (a ferromagnetic insulator: two filled bands up, one down) and
    ``si-soc-gw`` fixtures, with their settings in ``tools/make_post_fixtures.py``."""
    from ase import Atoms
    from ase.build import bulk

    from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
    from pwgui.core.qe.pseudos import PseudoLibrary
    from pwgui.core.structure.model import Structure
    from pwgui.core.workflow.recipes import plan_workflow

    def make(case, properties=("bse",), pseudo_dir=DATA / "pseudos-nc", moment=0.5, **system):
        library = PseudoLibrary([Path(pseudo_dir)])
        library.refresh()
        common = {"kspacing": 0.8}
        overrides = {"system": {"ecutwfc": 20.0, "ecutrho": 80.0, **system}}
        post = {
            "path_density": 5.0, "gw_kspacing": 0.8, "gw_block_ry": 2.0, "gw_rim_points": 20000,
            "gw_valence": 2, "gw_conduction": 2, "bse_valence": 1, "bse_conduction": 2,
        }  # fmt: skip
        if case == "hhe":
            atoms = Atoms("HHe", scaled_positions=[[0, 0, 0], [0.5] * 3], cell=[3.5] * 3, pbc=True)
            fixed = "tot_magnetization" in system
            options = CalcOptions(
                spin="collinear",
                occupations="fixed" if fixed else "smearing",
                smearing="gaussian",
                degauss_ev=0.05,
                per_kind={"starting_magnetization": {"H": moment}},
                overrides=overrides,
                **common,
            )
            files = {x: library.get(f"{x}_ONCV_PBE-1.0.oncvpsp.upf") for x in ("H", "He")}
            post.update(gw_nbnd=16, gw_check=True)
        else:
            atoms = bulk("Si", "diamond", a=5.43)
            options = CalcOptions(spin="soc", occupations="fixed", overrides=overrides, **common)
            files = {"Si": library.get("Si_r.upf")}
            post.update(gw_nbnd=24)
        s = Structure.from_ase(atoms, label=str(atoms.symbols))
        return plan_workflow(build_pw(s, files, options), list(properties), PostOptions(**post))

    return make


@pytest.fixture
def water(tmp_path):
    """``water(properties, **options)``: the workflow of the ``h2o-vibrations`` fixture (its
    settings in ``tools/make_post_fixtures.py``), with header-only O and H pseudopotentials."""
    from ase import Atoms

    from pwgui.core.qe.kpoints import KGamma
    from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
    from pwgui.core.qe.pseudos import PseudoLibrary
    from pwgui.core.structure.model import Structure
    from pwgui.core.workflow.recipes import plan_workflow

    pseudos = tmp_path / "water-pseudos"
    pseudos.mkdir()
    header = (DATA / "pseudos" / "Si_ONCV_PBE-1.2.upf").read_text()
    for element, valence in (("O", "6.00"), ("H", "1.00")):
        text = header.replace('element="Si"', f'element="{element}"').replace("4.00", valence)
        (pseudos / f"{element}.upf").write_text(text)
    lib = PseudoLibrary([pseudos])
    lib.refresh()

    def make(properties=("vibrations",), post=None, **options):
        d, z = 0.7618589582, 0.6068657984
        atoms = Atoms("OHH", [[0, 0, 0], [0, d, z], [0, -d, z]], cell=[7.0, 7.0, 7.0], pbc=True)
        atoms.center()
        s = Structure.from_ase(atoms, label="H2O")
        settings = {"occupations": "fixed", "kpoints": KGamma(), **options}
        calc = build_pw(s, {e: lib.get(f"{e}.upf") for e in "OH"}, CalcOptions(**settings))
        return plan_workflow(calc, list(properties), post or PostOptions(), name="H2O")

    return make


@pytest.fixture
def solvation_workflow(tmp_path):
    """``solvation_workflow("h2o" | "al", post, pseudo_dir=…)``: the workflows of the
    ``*-solvation`` fixtures, with their settings in ``tools/make_post_fixtures.py``. Without
    ``pseudo_dir`` the pseudopotentials are headers only."""
    from ase import Atoms
    from ase.build import fcc111

    from pwgui.core.qe.kpoints import KGamma
    from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
    from pwgui.core.qe.pseudos import PseudoLibrary
    from pwgui.core.structure.model import Structure
    from pwgui.core.workflow.recipes import plan_workflow

    def headers() -> Path:
        folder = tmp_path / "solvation-pseudos"
        if not folder.exists():
            folder.mkdir()
            text = (DATA / "pseudos" / "Si_ONCV_PBE-1.2.upf").read_text()
            for element, valence in (("O", "6.00"), ("H", "1.00"), ("Al", "3.00")):
                own = text.replace('element="Si"', f'element="{element}"').replace("4.00", valence)
                (folder / f"{element}.pbe.upf").write_text(own)
        return folder

    def make(case, post=None, pseudo_dir=None):
        lib = PseudoLibrary([pseudo_dir or headers()])
        lib.refresh()
        settings = {"precision": "low"}
        if case == "h2o":
            d, z = 0.7618589582, 0.6068657984
            atoms = Atoms("OHH", [[0, 0, 0], [0, d, z], [0, -d, z]], cell=[8.0, 8.0, 8.0])
            atoms.center()
            settings |= {"occupations": "fixed", "kpoints": KGamma()}
            cutoffs = {"ecutwfc": 30.0, "ecutrho": 240.0}
        else:
            atoms = fcc111("Al", (1, 1, 3), a=4.05, vacuum=7.5)
            atoms.pbc = (True, True, False)
            settings["kspacing"] = 0.45
            cutoffs = {"ecutwfc": 20.0, "ecutrho": 160.0}
        options = CalcOptions(**settings, overrides={"system": cutoffs})
        s = Structure.from_ase(atoms, label=case)
        pseudos = {e: lib.for_element(e)[0] for e in set(s.symbols)}
        calc = build_pw(s, pseudos, options)
        return plan_workflow(calc, ["solvation"], post or PostOptions(), name=case)

    return make


@pytest.fixture
def h3(tmp_path):
    """``h3(**changes)``: the workflow of the ``h3-neb`` fixture (H + H2 → H2 + H; its settings in
    ``tools/make_post_fixtures.py``) with a header-only pseudopotential. Keywords change its
    ``CalcOptions``; ``neb`` its ``NebOptions``."""
    from ase import Atoms

    from pwgui.core.qe.options import CalcOptions, NebOptions, ScanOptions, build_pw
    from pwgui.core.qe.pseudos import PseudoLibrary
    from pwgui.core.structure.model import Structure
    from pwgui.core.workflow.recipes import plan_from_options

    pseudos = tmp_path / "h-pseudos"
    pseudos.mkdir()
    header = (DATA / "pseudos" / "Si_ONCV_PBE-1.2.upf").read_text()
    (pseudos / "H.upf").write_text(
        header.replace('element="Si"', 'element="H"').replace("4.00", "1.00")
    )
    lib = PseudoLibrary([pseudos])
    lib.refresh()

    def end(xs, label):
        positions = [(x, 2.25, 2.25) for x in xs]
        atoms = Atoms("H3", positions, cell=[7.5, 4.5, 4.5], pbc=True)
        return Structure.from_ase(atoms, label=label)

    first = end((0.35, 3.75, 4.519), "H + H2").with_magmoms([0.5] * 3)
    last = end((2.981, 3.75, 7.148), "H2 + H")

    def make(neb=None, scan=None, **options):
        bands = NebOptions(**{"images": 5, "fmax_ev_ang": 0.1, **(neb or {})})
        chosen = {"neb": bands, "neb_final": last, "neb_keep_order": True, **(scan or {})}
        settings = CalcOptions(
            **{
                "precision": "low",
                "spin": "collinear",
                "kspacing": 2.0,
                "study": "neb",
                "scan": ScanOptions(**chosen),
                "overrides": {"system": {"ecutwfc": 25.0, "ecutrho": 100.0}},
                **options,
            }
        )
        calc = build_pw(first, {"H": lib.get("H.upf")}, settings)
        return plan_from_options(calc, settings, "H + H2")

    return make


def _script(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return path


def replay_steps(output: str) -> str:
    """The shell lines of ``PWGUI_FAKE_STEPS`` (see :func:`fake_qe`) for a program whose
    output file is ``output``."""
    return f"""if [ -n "$PWGUI_FAKE_STEPS" ]; then
  src="$PWGUI_FAKE_STEPS/$(basename "$PWD")"
  test -f "$src/{output}" || {{ echo "no recorded step in $src" >&2; exit 6; }}
  (cd "$src" && find . -type f ! -name '*.in' ! -name '*.out') | while IFS= read -r f; do
    mkdir -p "$(dirname "$f")" && cp "$src/$f" "$f"
  done
  cat "$src/{output}"
  exit 0
fi"""


@pytest.fixture
def eam_qe(tmp_path) -> Path:
    """A bin directory whose ``pw.x`` computes energies with a synthetic Fe-O EAM potential
    (``tests/fakes/eam``): real, deterministic numbers for SCF runs of Fe and O cells."""
    import sys

    d = tmp_path / "eam-bin"
    d.mkdir()
    script = Path(__file__).parent / "fakes" / "eam" / "pw_eam.py"
    _script(d / "pw.x", f'exec "{sys.executable}" "{script}" "$@"\n')
    return d


FAKE_PACKMOL = r"""
import os, sys, time
if sys.argv[1:]:
    print("packmol 100.4.0")
    sys.exit(0)
text = sys.stdin.read()
time.sleep(float(os.environ.get("PWGUI_FAKE_SLEEP", 0)))
if os.environ.get("PWGUI_FAKE_FAIL") == "packmol":
    print("  WARNING: packing did not converge after 5 loops (best f = 3.4994e+04)")
    open("packed.xyz", "w").write("0\n\n")
    sys.exit(173)
rows, placed = [], 0
for line in text.splitlines():
    words = line.split()
    if words[:1] == ["structure"]:
        name, fixed, count = words[1], False, 0
    elif words[:1] == ["number"]:
        count = int(words[1])
    elif words[:1] == ["fixed"]:
        fixed = True
    elif words[:2] == ["end", "structure"]:
        atoms = [a.split() for a in open(name).read().splitlines()[2:]]
        for _ in range(count):
            shift = 0.0 if fixed else 3.0 * placed
            placed += not fixed
            rows += [f"{a[0]} {a[1]} {a[2]} {float(a[3]) + shift:.5f}" for a in atoms]
open("packed.xyz", "w").write("\n".join([str(len(rows)), "Built with Packmol", *rows]) + "\n")
"""
FAKE_TBLITE = r"""
import json, os, sys, time
if "--version" in sys.argv:
    print("tblite version 0.8.0")
    sys.exit(0)
time.sleep(float(os.environ.get("PWGUI_FAKE_SLEEP", 0)))
if os.environ.get("PWGUI_FAKE_FAIL") == "tblite":
    print("No support for elements with Z >86.")
    sys.exit(1)
lines = open(sys.argv[-1]).read().splitlines()
n = int(lines[0].split()[0])
z = [float(x.split()[4]) / 0.529177 for x in lines[2 : 2 + n]]
k, z0 = 0.2, 5.0 / 0.529177  # springs along z to 5 Å
gradient = [g for x in z for g in (0.0, 0.0, k * (x - z0))]
energy = sum(0.5 * k * (x - z0) ** 2 for x in z)
out = sys.argv[sys.argv.index("--json") + 1]
json.dump({"version": "0.8.0", "energy": energy, "gradient": gradient}, open(out, "w"))
"""


@pytest.fixture
def fake_builders(tmp_path) -> Path:
    """A directory with fake ``packmol`` (stacks the molecules along z) and ``tblite`` (springs
    that pull every atom to z = 5 Å). ``PWGUI_FAKE_FAIL`` names the one that fails, as the real
    one does; ``PWGUI_FAKE_SLEEP`` makes each run last that many seconds."""
    bin_dir = tmp_path / "builders-bin"
    bin_dir.mkdir()
    for name, text in (("packmol", FAKE_PACKMOL), ("tblite", FAKE_TBLITE)):
        path = bin_dir / name
        path.write_text(f"#!{sys.executable}\n{text}", encoding="utf-8")
        path.chmod(0o755)
    return bin_dir


@pytest.fixture
def fake_qe(tmp_path) -> Path:
    """A bin directory with fake ``pw.x`` and ``mpirun`` scripts (POSIX). ``PWGUI_FAKE`` selects
    the behavior: unset (success, writes a real Si XML), ``crash``, ``sleep`` (``PWGUI_FAKE_SLEEP``
    seconds, default 30, or until the file ``PWGUI_FAKE_UNTIL`` exists; then success), ``nodone``,
    or ``replay:<pw.out>``: writes that file in chunks of 40 lines (``PWGUI_FAKE_DELAY`` s apart,
    default 0.02), holding 30 s after line ``PWGUI_FAKE_PAUSE_AT`` if set, then succeeds like the
    default, writing the XML named by ``PWGUI_FAKE_XML`` (default: the Si SCF XML).

    Workflows: fake ``dos.x``, ``projwfc.x``, ``pp.x`` and ``hp.x`` check that their input names
    an existing ``outdir`` and write the files it names (hp.x: ``<prefix>.Hubbard_parameters.dat``,
    a copy of ``PWGUI_FAKE_HP_DAT``, default the real bcc Fe table in ``tests/data/qe/hp``).
    ``PWGUI_FAKE_FAIL`` crashes, and ``PWGUI_FAKE_HOLD`` holds for 30 s, the runs it names: a
    pw.x ``calculation`` (``nscf``) or a program (``dos.x``). pw.x ``bands``/``nscf`` runs fail
    without their parent's charge density.

    ``pw.x --environ`` (M6 WP6) needs ``environ.in``; without ``PWGUI_FAKE_STEPS`` it runs like a
    build without Environ, which ignores the option.

    epsilon.x (M5 WP8) writes ``epsr/epsi/eels/ieps_<prefix>.dat`` with two rows.

    Wannier90 (M5 WP7): fake ``pw2wannier90.x`` needs ``<seed>.nnkp`` and writes ``.mmn``,
    ``.amn`` and ``.eig``; ``wannier90.x -pp`` writes ``.nnkp``; a run needs those three files.
    Both replay ``PWGUI_FAKE_STEPS`` like the QE programs (wannier90.x prints
    ``<step>/wannier90.out``).

    Other codes: ``wannier90.x``/``postw90.x`` print a version for ``-v`` and log ``All done``
    to ``<seed>.wout`` (``PWGUI_FAKE_FAIL`` names them: an error that still exits 0, as
    Wannier90 does); ``bader`` needs its cube and prints ``NUMBER OF ELECTRONS``; ``btp2`` only
    exists.

    ``PWGUI_FAKE_STEPS=<dir>`` replays real workflow runs: every program prints the output of
    the step it runs as (``<dir>/<step>/<program>.out``, the step being its directory's name)
    and copies that step's other files except inputs (the ``post_run`` fixtures' layout).

    ``p2y`` and ``yambo`` (M6 WP7) exit with status 0 on every error, as the real ones do."""
    d = tmp_path / "fake-bin"
    d.mkdir()
    xml = DATA / "qe" / "xml" / "si-fixed.xml"
    # A fake pw.x: records its arguments and OMP_NUM_THREADS, "runs" and writes the XML.
    _script(
        d / "pw.x",
        f"""echo "args: $*" > args.txt
echo "omp: $OMP_NUM_THREADS" >> args.txt
case "$*" in *--environ*)
  test -f environ.in || {{ echo "no environ.in" >&2; exit 7; }}
  if [ "$PWGUI_FAKE_FAIL" = pw-environ.x ]; then exit 1; fi
  {replay_steps("pw-environ.out")}
  cp pw-environ.in pw.in ;;
esac
test -f pw.in || {{ echo "no pw.in" >&2; exit 3; }}
calc=$(sed -n "s/^ *calculation *= *'\\(.*\\)'.*/\\1/p" pw.in)
case "$calc" in bands|nscf)
  test -f out/pwgui.save/data-file-schema.xml || {{ echo "no charge density" >&2; exit 5; }} ;;
esac
if [ "$PWGUI_FAKE_HOLD" = "$calc" ]; then sleep 30; fi
if [ "$PWGUI_FAKE_FAIL" = "$calc" ]; then echo "     Error in routine fake (1):" > CRASH; exit 1; fi
{replay_steps("pw.out")}
case "$PWGUI_FAKE" in
  replay:*)
    n=0
    while IFS= read -r line || [ -n "$line" ]; do
      printf '%s\n' "$line"
      n=$((n + 1))
      if [ "$n" = "${{PWGUI_FAKE_PAUSE_AT:-0}}" ]; then sleep 30; fi
      if [ $((n % 40)) -eq 0 ]; then sleep "${{PWGUI_FAKE_DELAY:-0.02}}"; fi
    done < "${{PWGUI_FAKE#replay:}}"
    mkdir -p out/pwgui.save && cp "${{PWGUI_FAKE_XML:-{xml}}}" out/pwgui.save/data-file-schema.xml
    exit 0 ;;
esac
echo "     Program PWSCF v.7.5 starts on"
case "$PWGUI_FAKE" in
  crash) cat > CRASH <<'END'
 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
     Error in routine cdiaghg (12):
     problems computing cholesky
 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
END
    exit 1 ;;
  sleep)
    if [ -n "$PWGUI_FAKE_UNTIL" ]; then
      n=0; while [ ! -e "$PWGUI_FAKE_UNTIL" ] && [ "$n" -lt 600 ]; do sleep 0.1; n=$((n + 1)); done
    else sleep "${{PWGUI_FAKE_SLEEP:-30}}"; fi ;;
  nodone) exit 0 ;;
esac
mkdir -p out/pwgui.save && cp {xml} out/pwgui.save/data-file-schema.xml
echo "!    total energy              =     -93.45129406 Ry"
echo "     JOB DONE."
""",
    )
    _script(
        d / "mpirun",
        # Like Fedora's Open MPI 5 mpirun: needs its prterun on PATH (it does not look in its
        # own directory) and fails the same way otherwise.
        "command -v prterun > prterun.txt || {\n"
        '  echo "Open MPI\'s mpirun command was unable to find an underlying prterun" >&2\n'
        "  exit 1\n"
        "}\n"
        'echo "mpirun: $*" > mpirun.txt\n'
        'while [ "$1" != "-np" ]; do shift; done\n'
        'shift 2\nexec "$@"\n',
    )
    _script(d / "prterun", "exit 0\n")
    hp_dat = DATA / "qe" / "hp" / "fe-bcc.Hubbard_parameters.dat"
    for program in (
        "dos.x",
        "projwfc.x",
        "pp.x",
        "hp.x",
        "pw2wannier90.x",
        "epsilon.x",
        "turbo_lanczos.x",
        "turbo_eels.x",
        "turbo_spectrum.x",
        "ph.x",
    ):
        _script(
            d / program,
            f"""prog={program}
while [ "$#" -gt 0 ] && [ "$1" != "-in" ]; do shift; done
input="$2"
test -f "$input" || {{ echo "no input $input" >&2; exit 3; }}
if [ "$prog" = ph.x ]; then
  # what a real ph.x leaves when it is stopped at the first of three q-points
  saved=$(sed -n "s/^ *outdir *= *'\\(.*\\)'.*/\\1/p" "$input")/_ph0/pwgui.phsave
  if grep -q "recover = .true." "$input"; then
    test -f "$saved/status_run.xml" || {{ echo "nothing to recover" >&2; exit 5; }}
    ls "$saved/.." | grep -q recover && {{ echo "stale restart file" >&2; exit 6; }}
  else
    printf '     (   3 q-points):\n       N         xq(1)         xq(2)         xq(3)\n'
    printf '       1   0.000000000   0.000000000   0.000000000\n'
    printf '       2  -0.353553391  -0.353553391   0.353553391\n'
    printf '       3  -0.707106781   0.000000000   0.000000000\n'
    printf '     Calculation of q =    0.0000000   0.0000000   0.0000000\n'
    printf '     There are    2 irreducible representations\n'
    printf '     Representation #   2 modes #   4   5   6\n'
    printf '      iter #   1 total cpu time :     0.6 secs   av.it.:   4.6\n'
    printf '      thresh= 1.000E-02 alpha_mix =  0.700 |ddv_scf|^2 =  1.837E-07\n'
    printf '      iter #   2 total cpu time :     0.7 secs   av.it.:   8.4\n'
    printf '      thresh= 4.286E-05 alpha_mix =  0.700 |ddv_scf|^2 =  2.827E-09\n'
    mkdir -p "$saved"
    for f in control_ph status_run patterns.1 dynmat.1.1; do echo "<a/>" > "$saved/$f.xml"; done
    printf '<a' > "$saved/dynmat.1.2.xml"
    touch "$saved/../pwgui.recover1"
  fi
  if grep -q fildvscf "$input"; then  # what EPW reads (at most 8 q-points in the fixtures)
    for q in 1 2 3 4 5 6 7 8; do
      where="$saved/.."
      if [ "$q" != 1 ]; then where="$saved/../pwgui.q_$q"; mkdir -p "$where"; fi
      echo fake > "$where/pwgui.dvscf1"; echo fake > "pwgui.dyn$q"
    done
  fi
fi
if [ "$PWGUI_FAKE_HOLD" = "$prog" ]; then sleep 30; fi
if [ "$PWGUI_FAKE_FAIL" = "$prog" ]; then echo "     Error in routine fake (1):" > CRASH; exit 1; fi
if [ "$prog" = pw2wannier90.x ]; then touch pwgui.mmn pwgui.amn pwgui.eig; fi
{replay_steps(program.removesuffix(".x") + ".out")}
echo "     Program $prog v.7.5 starts on"
if [ "$prog" = pw2wannier90.x ]; then
  test -f pwgui.nnkp || {{ echo "no pwgui.nnkp" >&2; exit 7; }}
fi
outdir=$(sed -n "s/^ *outdir *= *'\\(.*\\)'.*/\\1/p" "$input")
test -f "$outdir/pwgui.save/data-file-schema.xml" || {{ echo "no data in $outdir" >&2; exit 4; }}
for f in $(sed -n "s/^ *\\(fildos\\|filband\\|fileout\\) *= *'\\(.*\\)'.*/\\2/p" "$input"); do
  echo fake > "$f"
done
pdos=$(sed -n "s/^ *filpdos *= *'\\(.*\\)'.*/\\1/p" "$input")
if [ -n "$pdos" ]; then echo fake > "$pdos.pdos_tot"; fi
if [ "$prog" = turbo_spectrum.x ]; then
  prefix=$(sed -n "s/^ *prefix *= *'\\(.*\\)'.*/\\1/p" "$input")
  printf '# w\n     chi_1_1= 0.0 1.0 0.0\n     chi_1_1= 1.0 2.0 0.5\n' > "$prefix.plot_chi.dat"
  printf '# w S\n 0.0 0.0\n 1.0 0.5\n' > "$prefix.plot_S.dat"
  printf '# w a b c d\n 0.0 1.0 0.0 1.0 0.0\n 1.0 1.0 0.5 1.0 0.5\n' > "$prefix.plot_eps.dat"
fi
if [ "$prog" = ph.x ]; then printf '   2   2   2\n   3\n' > pwgui.dyn0; fi
if [ "$prog" = epsilon.x ]; then
  prefix=$(sed -n "s/^ *prefix *= *'\\(.*\\)'.*/\\1/p" "$input")
  for f in epsr epsi eels ieps; do
    printf '# grid\n#\n 0.0 1.0 1.0 1.0\n 1.0 2.0 2.0 2.0\n' > "${{f}}_$prefix.dat"
  done
fi
if [ "$prog" = hp.x ]; then
  prefix=$(sed -n "s/^ *prefix *= *'\\(.*\\)'.*/\\1/p" "$input")
  cp "${{PWGUI_FAKE_HP_DAT:-{hp_dat}}}" "$prefix.Hubbard_parameters.dat"
fi
echo "     JOB DONE."
""",
        )
    # neb.x (M6 WP5): out of steps, it leaves its files, says so with JOB DONE and exits 1
    _script(
        d / "neb.x",
        f"""while [ "$#" -gt 0 ] && [ "$1" != "-in" ]; do shift; done
grep -q "^BEGIN_PATH_INPUT" "$2" || {{ echo "no path in $2" >&2; exit 3; }}
if [ "$PWGUI_FAKE_HOLD" = neb.x ]; then
  echo "     ------------------------------ iteration   1 ------------------------------"
  echo "     tcpu =      1.0    self-consistency for image   2"
  sleep 30
fi
if [ "$PWGUI_FAKE_FAIL" = neb.x ]; then
  src="$PWGUI_FAKE_STEPS/neb"
  cp "$src"/pwgui.* .
  sed '/convergence achieved/,$d' "$src/neb.out"
  echo "     neb: reached the maximum number of steps"
  echo "Note: The following floating-point exceptions are signalling: IEEE_DENORMAL" >&2
  echo "     JOB DONE."
  exit 1
fi
{replay_steps("neb.out")}
echo "     JOB DONE."
""",
    )
    # epw.x (M6 WP9): one pool per process, everything it reads must be linked into place, and it
    # never says JOB DONE
    _script(
        d / "epw.x",
        f"""ranks=1; [ -f mpirun.txt ] && ranks=$(sed -n 's/.*-np \\([0-9]*\\).*/\\1/p' mpirun.txt)
pools=1
while [ "$#" -gt 0 ] && [ "$1" != "-in" ]; do [ "$1" = -nk ] && pools=$2; shift; done
if [ "$ranks" != "$pools" ]; then
  echo "     Number of processes must be equal to product of pools" > CRASH; exit 1
fi
if [ "$PWGUI_FAKE_HOLD" = epw.x ]; then sleep 30; fi
if [ "$PWGUI_FAKE_FAIL" = epw.x ]; then
  echo "     Error in routine fake (1):" > CRASH; exit 1
fi
needed="pwgui.ukk crystal.fmt epwdata.fmt vmedata.fmt dmedata.fmt wigner.fmt"
if grep -q "eliashberg = .true." "$2" && grep -q "elph = .false." "$2"; then
  # the Eliashberg equations (WP13) read the a2f step's files alone
  needed="crystal.fmt pwgui.a2f"
  if grep -q "laniso = .true." "$2"; then needed="crystal.fmt selecq.fmt out/pwgui.ephmat/npool"; fi
  for f in $needed; do test -f "$f" || {{ echo "no $f" >&2; exit 6; }}; done
  {replay_steps("epw.out")}
fi
outdir=$(sed -n "s/^ *outdir *= *'\\(.*\\)'.*/\\1/p" "$2")
test -d "$outdir/pwgui.save" || {{ echo "no data in $outdir" >&2; exit 4; }}
if grep -q "wannierize = .true." "$2"; then
  for f in dyn_q1 dvscf_q1 dyn_q3 dvscf_q3 phsave; do
    test -e "save/pwgui.$f" || {{ echo "no save/pwgui.$f" >&2; exit 5; }}
  done
  echo fake > "$outdir/pwgui.epmatwp"
  for f in $needed; do echo fake > "$f"; done
else
  for f in "$outdir/pwgui.epmatwp" $needed; do
    test -f "$f" || {{ echo "no $f" >&2; exit 6; }}
  done
  if [ -e restart_0.fmt ]; then echo "stale restart file" >&2; exit 7; fi
  echo fake > restart_0.fmt
  if grep -q "ephwrite = .true." "$2"; then
    mkdir -p "$outdir/pwgui.ephmat"
    echo fake > "$outdir/pwgui.ephmat/npool"
    echo fake > selecq.fmt
  fi
fi
{replay_steps("epw.out")}
echo "     Total program execution"
""",
    )
    # q2r.x and matdyn.x (M6 WP1) read the file the step above wrote, by its relative path
    for program, needs in (("q2r.x", "fildyn"), ("matdyn.x", "flfrc")):
        _script(
            d / program,
            f"""while [ "$#" -gt 0 ] && [ "$1" != "-in" ]; do shift; done
if [ "$PWGUI_FAKE_HOLD" = {program} ]; then sleep 30; fi
if [ "$PWGUI_FAKE_FAIL" = {program} ]; then
  echo "     Error in routine fake (1):" > CRASH; exit 1
fi
{replay_steps(program.removesuffix(".x") + ".out")}
file=$(sed -n "s/^ *{needs} *= *'\\(.*\\)'.*/\\1/p" "$2")
ls "$file"* > /dev/null 2>&1 || {{ echo "no $file" >&2; exit 4; }}
for f in $(sed -n "s/^ *\\(fldos\\|flvec\\) *= *'\\([^ ].*\\)'.*/\\2/p" "$2"); do
  echo fake > "$f"
done
if [ {program} = q2r.x ]; then echo fake > pwgui.fc; fi
echo "     JOB DONE."
""",
        )
    # Wannier90 3.1 (src/io.F90): -v prints the version; a run logs to <seed>.wout and, built
    # without MPI, exits 0 even on errors (Fortran STOP), leaving "Exiting......." in the log.
    for program, title, done in (
        ("wannier90.x", "Wannier90", "All done: wannier90 exiting"),
        ("postw90.x", "Postw90", "All done: postw90 exiting"),
    ):
        _script(
            d / program,
            f"""if [ "$1" = -v ]; then echo "{title}: 3.1.0"; exit 0; fi
for seed in "$@"; do :; done
test -f "$seed.win" || {{ echo " Exiting.......  no $seed.win"; exit 0; }}
if [ "$PWGUI_FAKE_FAIL" = {program} ]; then
  printf ' Exiting.......\n fake error\n' > "$seed.wout"; exit 0
fi
if [ -n "$PWGUI_FAKE_STEPS" ]; then
  src="$PWGUI_FAKE_STEPS/$(basename "$PWD")"
  test -f "$src/wannier90.out" || {{ echo "no recorded step in $src" >&2; exit 6; }}
  (cd "$src" && find . -type f ! -name '*.win' ! -name wannier90.out) | while IFS= read -r f; do
    cp "$src/$f" "$f"
  done
  cat "$src/wannier90.out"; exit 0
fi
case " $* " in *" -pp "*)
  echo " Exiting... $seed.nnkp written." > "$seed.wout"; echo fake > "$seed.nnkp"; exit 0 ;;
esac
if [ "{program}" = wannier90.x ]; then
  for f in mmn amn eig; do
    test -f "$seed.$f" || {{ echo " Exiting.......  no $seed.$f" > "$seed.wout"; exit 0; }}
  done
fi
echo " {done}" > "$seed.wout"
""",
        )
    # btp2 (M5 WP10): ``interpolate`` writes the .bt2, ``integrate`` the tensors (one row)
    _script(
        d / "btp2",
        f"""prog=btp2
if [ "$PWGUI_FAKE_HOLD" = "$prog" ]; then sleep 30; fi
if [ "$PWGUI_FAKE_FAIL" = "$prog" ]; then echo "  error" >&2; exit 1; fi
echo "args: $*" >> args.txt
{replay_steps("btp2.out")}
case "$1" in
  interpolate) for last; do :; done
    test -f "$last/data-file-schema.xml" || {{ echo "no XML in $last" >&2; exit 3; }}
    echo fake > interpolation.bt2 ;;
  integrate) test -f "$2" || {{ echo "no $2" >&2; exit 4; }}
    printf '# Ef T N sigma S kappa\\n0.5 300 0.0' > interpolation.condtens
    for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27; do
      printf ' 1.0' >> interpolation.condtens; done
    echo >> interpolation.condtens
    printf '0.6 300 0.0' >> interpolation.condtens
    for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27; do
      printf ' 2.0' >> interpolation.condtens; done
    echo >> interpolation.condtens ;;
  *) exit 2 ;;
esac
""",
    )
    # Yambo (M6 WP7): p2y needs the nscf's XML and writes SAVE/; yambo without -F is the setup.
    # As the real ones, they print nothing and exit with 0 even on errors (PWGUI_FAKE_FAIL).
    _script(
        d / "p2y",
        f"""prog=p2y
echo "args: $*" > args.txt
if [ "$PWGUI_FAKE_FAIL" = "$prog" ]; then
  echo "[ERROR] Non-symmorphic symmetry operations are not supported!" > l_p2y; exit 0; fi
test -f "$2/data-file-schema.xml" || exit 0
mkdir -p SAVE && echo fake > SAVE/ns.db1 && echo fake > SAVE/ns.wf
{replay_steps("p2y.out")}
echo " <--->  == P2Y completed ==" > l_p2y
""",
    )
    _script(
        d / "yambo",
        f"""prog=yambo
if [ "$1" = -version ]; then
  echo "This is yambo - MPI - Ver. 5.3.0 Revision 1 Hash 1"; exit 0; fi
echo "args: $*" > args.txt
test -f "$2/SAVE/ns.db1" || exit 0
if [ "$3" != -F ]; then
  echo fake > "$2/SAVE/ndb.kindx"
  {replay_steps("yambo.out")}
  echo " [06] Game Over & Game summary" > r_setup; exit 0
fi
test -f "$2/SAVE/ndb.kindx" || exit 0  # without the setup, the real one stops silently
if [ "$PWGUI_FAKE_HOLD" = "$prog" ]; then sleep 30; fi
if [ "$PWGUI_FAKE_FAIL" = "$prog" ]; then
  echo " report" > r-gw_fake
  echo "[ERROR] Error in parallel wf distribution (Dipole ic)" > l-gw_fake; exit 0; fi
case "$*" in *"-J eh,"*) mkdir -p eh && echo fake > eh/ndb.BS_diago_Q1 ;; esac  # a BSE run
{replay_steps("yambo.out")}
echo " [10] Game Over & Game summary" > r-gw_fake
""",
    )
    # ypp says "Game Over" even without the databases it needs: only its table marks success
    _script(
        d / "ypp",
        f"""prog=ypp
echo "args: $*" > args.txt
if [ "$1" = -F ]; then  # one exciton (M6 WP14): PWGUI_FAKE_EXCITON has recorded files
  if [ "$PWGUI_FAKE_HOLD" = exciton ]; then sleep 30; fi
  if [ "$PWGUI_FAKE_FAIL" = exciton ]; then
    echo " <---> [ERROR] Hole coordinates in input must be positive" > l-fake; exit 0; fi
  if grep -q amplitude ypp.in; then part=weights; else part=wave; fi
  echo run >> "$PWGUI_FAKE_EXCITON/$part.count"
  cp "$PWGUI_FAKE_EXCITON/$part"/o-* .; exit 0
fi
if [ "$PWGUI_FAKE_FAIL" != "$prog" ]; then
  printf '# E [ev] Strength Index\\n 2.0 1.0 1\\n' > o-sorted.exc_qpt1_E_sorted
  {replay_steps("ypp.out")}
fi
echo " [09] Game Over & Game summary" > r-sorted_excitons
""",
    )
    # bader (M5 WP9): ``bader <cube> [-ref <cube>] ...`` needs its cubes, writes ACF.dat and
    # prints the line that marks success
    _script(
        d / "bader",
        f"""prog=bader
test -f "$1" || {{ echo "no cube $1" >&2; exit 3; }}
if [ "$PWGUI_FAKE_HOLD" = "$prog" ]; then sleep 30; fi
if [ "$PWGUI_FAKE_FAIL" = "$prog" ]; then echo "  error" >&2; exit 1; fi
echo "args: $*" > args.txt
{replay_steps("bader.out")}
printf ' # X Y Z CHARGE MIN-DIST VOL\\n 1 0.0 0.0 0.0 3.0 1.0 10.0\\n' > ACF.dat
echo "    NUMBER OF ELECTRONS:        3.00000"
""",
    )
    return d


FAKE_REMOTE_BIN = Path(__file__).parent / "fakes" / "remote"


@dataclass(frozen=True)
class FakeRemote:
    """The fake tools' directory and the call log they append to."""

    bin_dir: Path
    log: Path

    def calls(self, program: str | None = None) -> list[dict[str, Any]]:
        if not self.log.exists():
            return []
        entries = [
            json.loads(line)
            for line in self.log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if program is not None:
            return [entry for entry in entries if entry["program"] == program]
        return entries


@pytest.fixture
def fake_remote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeRemote:
    """Put fake ssh/rsync/sbatch/squeue/sacct/scancel/srun first on PATH."""
    for path in FAKE_REMOTE_BIN.iterdir():
        if path.is_file():
            path.chmod(0o755)
    log = tmp_path / "remote.log"
    monkeypatch.setenv("FAKE_REMOTE_LOG", str(log))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "xdg-runtime"))
    monkeypatch.setenv("PATH", f"{FAKE_REMOTE_BIN}{os.pathsep}{os.environ['PATH']}")
    return FakeRemote(FAKE_REMOTE_BIN, log)
