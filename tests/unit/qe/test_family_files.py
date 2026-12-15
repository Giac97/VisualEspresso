# SPDX-License-Identifier: GPL-3.0-or-later
"""Downloading a family's pseudopotential files (``core/qe/family_files.py``) with synthetic
archives made of the synthetic UPF fixtures: never real family files, never the network."""

import dataclasses
import hashlib
import io
import os
import tarfile
import threading
from pathlib import Path

import pytest

from pwgui.config import Config
from pwgui.core.qe import families
from pwgui.core.qe.families import FamilyError, family_spec
from pwgui.core.qe.family_files import default_family_dir, fetch_family_files
from tests.unit.qe.test_families import (
    DOJO,
    PSEUDOS,
    SYNTHETIC_REPOS,
    djrepo_archive,
    oncv_family,
    write_cached_family,
)

ONCV = "Si_ONCV_PBE-1.2.upf"


def tarball(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        folder = tarfile.TarInfo("./sub")
        folder.type = tarfile.DIRTYPE
        archive.addfile(folder)
    return buffer.getvalue()


def pin(monkeypatch, key: str = DOJO, archive: bytes = b"", **changes) -> None:
    """Pin ``archive`` as the family's download (as PWGui pins the real ones)."""
    spec = dataclasses.replace(
        family_spec(key), archive_sha256=hashlib.sha256(archive).hexdigest(), **changes
    )
    specs = tuple(spec if s.key == key else s for s in families.FAMILIES)
    monkeypatch.setattr(families, "FAMILIES", specs)


def serving(data: bytes, seen: list | None = None):
    def download(url: str, path: Path, progress) -> None:
        if seen is not None:
            seen.append(url)
        path.write_bytes(data)
        if progress is not None:
            progress(len(data) // 2, 0)
            progress(len(data), 0)

    return download


@pytest.fixture
def archive() -> bytes:
    oncv = (PSEUDOS / ONCV).read_bytes()
    return tarball(
        {
            f"./{ONCV}": oncv,
            "README": b"not a pseudopotential",
            "../escape.upf": oncv,  # a family file under another name: ignored
            "./Fe.upf": b"not the family's Fe",
        }
    )


def test_installs_the_family_files(monkeypatch, tmp_path, archive) -> None:
    write_cached_family(oncv_family())
    pin(monkeypatch, archive=archive)
    seen: list[str] = []
    steps: list[tuple[int, int]] = []
    target = tmp_path / "dojo"
    report = fetch_family_files(
        DOJO, target, progress=lambda d, t: steps.append((d, t)), download=serving(archive, seen)
    )
    assert seen == ["https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_upf.tgz"]
    assert report.written == (ONCV,)
    assert report.directory == target
    assert (target / ONCV).read_bytes() == (PSEUDOS / ONCV).read_bytes()
    assert sorted(p.name for p in target.iterdir()) == [ONCV]  # no part file, nothing else
    assert not (tmp_path / "escape.upf").exists()
    assert set(report.ignored) == {"README", "../escape.upf", "./Fe.upf"}
    total = family_spec(DOJO).archive_size
    assert steps == [(len(archive) // 2, total), (len(archive), total)]  # size as estimate
    assert report.summary().startswith("PseudoDojo NC SR 0.4 standard (PBE): 1 files written")
    again = fetch_family_files(DOJO, target, download=serving(archive))
    assert (again.written, again.present) == ((), (ONCV,))


def test_never_overwrites_a_different_file(monkeypatch, tmp_path, archive) -> None:
    write_cached_family(oncv_family())
    pin(monkeypatch, archive=archive)
    (tmp_path / ONCV).write_text("my own file")
    report = fetch_family_files(DOJO, tmp_path, download=serving(archive))
    assert report.conflicts == (ONCV,)
    assert (tmp_path / ONCV).read_text() == "my own file"
    assert "1 not overwritten" in report.summary()


def test_checksum_mismatch_installs_nothing(tmp_path, archive) -> None:
    write_cached_family(oncv_family())  # pinned: the real archive's sha256
    with pytest.raises(FamilyError, match="changed upstream"):
        fetch_family_files(DOJO, tmp_path, download=serving(archive))
    assert list(tmp_path.iterdir()) == []


def test_cancel_and_network_errors(monkeypatch, tmp_path, archive) -> None:
    write_cached_family(oncv_family())
    pin(monkeypatch, archive=archive)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(FamilyError, match="cancelled"):
        fetch_family_files(DOJO, tmp_path, cancel=cancel, download=serving(archive))
    assert list(tmp_path.iterdir()) == []

    def offline(url, path, progress):
        raise OSError("no route to host")

    with pytest.raises(FamilyError, match=r"Could not download .*no route to host"):
        fetch_family_files(DOJO, tmp_path, download=offline)


def test_fetches_missing_metadata_first(monkeypatch, tmp_path, archive) -> None:
    metadata = djrepo_archive(SYNTHETIC_REPOS)
    pin(monkeypatch, archive=archive, sha256=hashlib.sha256(metadata).hexdigest())
    monkeypatch.setattr(families, "_download", lambda url: metadata)
    report = fetch_family_files(DOJO, tmp_path, download=serving(archive))
    assert families.family_available(DOJO)
    assert report.written == ()  # the synthetic metadata names other files


def test_default_directory_and_shipped_family(monkeypatch, archive) -> None:
    home = default_family_dir("sssp-1.3-pbe-efficiency")
    assert home.name == "sssp-1.3-pbe-efficiency"
    assert home.parent == Path(os.environ["PWGUI_PSEUDO_HOME"])
    pin(monkeypatch, "sssp-1.3-pbe-efficiency", archive)
    report = fetch_family_files("sssp-1.3-pbe-efficiency", download=serving(archive))
    assert report.directory == home
    assert report.written == ()  # the synthetic files are not SSSP's
    with pytest.raises(FamilyError, match="Unknown pseudopotential family"):
        fetch_family_files("gbrv", download=serving(archive))


def test_config_with_pseudo_dir(tmp_path, monkeypatch) -> None:
    qe_default = tmp_path / "espresso"
    monkeypatch.setenv("ESPRESSO_PSEUDO", str(qe_default))
    new = tmp_path / "sssp"
    assert Config().with_pseudo_dir(new).pseudo_dirs == (new,)  # no QE default directory
    qe_default.mkdir()
    assert Config().with_pseudo_dir(new).pseudo_dirs == (qe_default, new)  # kept
    config = Config(pseudo_dirs=(tmp_path / "a",))
    once = config.with_pseudo_dir(new)
    assert once.pseudo_dirs == (tmp_path / "a", new)
    assert once.with_pseudo_dir(new) == once  # no duplicates
