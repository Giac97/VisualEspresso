# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared fixtures. Tests never read or write the user's real PWGui configuration, cache or runs."""

from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"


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
            job = attach(job_file.parent)
            if job is not None and not job.finished:
                job.cancel()


@pytest.fixture
def data_dir() -> Path:
    return DATA


def _script(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return path


@pytest.fixture
def fake_qe(tmp_path) -> Path:
    """A bin directory with fake ``pw.x`` and ``mpirun`` scripts (POSIX). ``PWGUI_FAKE`` selects
    the behavior: unset (success, writes a real Si XML), ``crash``, ``sleep`` (``PWGUI_FAKE_SLEEP``
    seconds, default 30, then success), ``nodone``, or ``replay:<pw.out>``: writes that file in
    chunks of 40 lines (``PWGUI_FAKE_DELAY`` s apart, default 0.02), holding 30 s after line
    ``PWGUI_FAKE_PAUSE_AT`` if set, then succeeds like the default, writing the XML named by
    ``PWGUI_FAKE_XML`` (default: the Si SCF XML)."""
    d = tmp_path / "fake-bin"
    d.mkdir()
    xml = DATA / "qe" / "xml" / "si-fixed.xml"
    # A fake pw.x: records its arguments and OMP_NUM_THREADS, "runs" and writes the XML.
    _script(
        d / "pw.x",
        f"""echo "args: $*" > args.txt
echo "omp: $OMP_NUM_THREADS" >> args.txt
test -f pw.in || {{ echo "no pw.in" >&2; exit 3; }}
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
  sleep) sleep "${{PWGUI_FAKE_SLEEP:-30}}" ;;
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
    return d
