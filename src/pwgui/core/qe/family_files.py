# SPDX-License-Identifier: GPL-3.0-or-later
"""Download a pseudopotential family's files: ``pwgui pseudo fetch``, Tools → Pseudopotential
Library → Families → Download Files.

The family's archive (SSSP from the Materials Cloud Archive, PseudoDojo from pseudo-dojo.org) is
downloaded only when the user asks, checked against the sha256 PWGui pins, and unpacked into a
directory of its own (default ``<pseudo home>/<key>``; PseudoDojo's tables share file names such
as ``Fe.upf``). Only files whose md5 belongs to the family are written, by base name, so an
archive cannot write elsewhere; a different file that is already there is never overwritten.
PWGui itself never ships pseudopotential files.
"""

from __future__ import annotations

import hashlib
import os
import tarfile
import threading
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from pwgui.core.qe.families import (
    FamilyError,
    PseudoFamily,
    family_available,
    family_spec,
    fetch_family_metadata,
    load_family,
)

#: ``progress(done_bytes, total_bytes)``; total is an estimate when the server sends none
Progress = Callable[[int, int], None]
_CHUNK = 1 << 16


def default_family_dir(key: str) -> Path:
    from pwgui.config import default_pseudo_home

    return default_pseudo_home() / family_spec(key).key


@dataclass(frozen=True)
class FetchReport:
    """What :func:`fetch_family_files` did."""

    family: PseudoFamily
    directory: Path
    written: tuple[str, ...] = ()  # file names written
    present: tuple[str, ...] = ()  # already there with the family's content
    conflicts: tuple[str, ...] = ()  # there with other content: left alone
    ignored: tuple[str, ...] = field(default=())  # archive members that are not family files

    @property
    def elements(self) -> int:
        return len(self.written) + len(self.present)

    def summary(self) -> str:
        text = (
            f"{self.family.spec.label}: {len(self.written)} files written, "
            f"{len(self.present)} already present in {self.directory}"
        )
        if self.conflicts:
            text += (
                f"; {len(self.conflicts)} not overwritten (another file of that name is there: "
                f"{', '.join(self.conflicts[:5])}{', …' if len(self.conflicts) > 5 else ''})"
            )
        return text


def _download_to(url: str, path: Path, progress: Progress | None = None) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "pwgui"})
    with urllib.request.urlopen(request, timeout=60) as response, path.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(_CHUNK):
            out.write(chunk)
            done += len(chunk)
            if progress is not None:
                progress(done, total)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _file_md5(path: Path) -> str:
    from pwgui.core.qe.pseudos import file_md5

    return file_md5(path)


def fetch_family_files(
    key: str,
    directory: Path | None = None,
    progress: Progress | None = None,
    cancel: threading.Event | None = None,
    download: Callable[[str, Path, Progress | None], None] | None = None,
) -> FetchReport:
    """Download the family's archive, check its pinned sha256 and put the family's files in
    ``directory`` (default :func:`default_family_dir`). PseudoDojo metadata is fetched first
    when it is missing (it is needed to know the family's files). ``cancel`` stops the download
    between chunks (:class:`FamilyError`)."""
    spec = family_spec(key)
    if not spec.archive_url:
        raise FamilyError(f"No download is known for {spec.label}.")
    family = (
        load_family(spec.key) if family_available(spec.key) else fetch_family_metadata(spec.key)
    )
    target = Path(directory).expanduser() if directory is not None else default_family_dir(key)
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise FamilyError(f"Cannot create {target}: {exc}. Choose another directory.") from None
    part = target / f".{spec.key}.download"
    expected = spec.archive_size

    def report(done: int, total: int) -> None:
        if cancel is not None and cancel.is_set():
            raise FamilyError(f"Download of {spec.label} cancelled.")
        if progress is not None:
            progress(done, total or expected)

    try:
        try:
            (download or _download_to)(spec.archive_url, part, report)
        except OSError as exc:
            raise FamilyError(
                f"Could not download {spec.archive_url}: {exc}. Check the connection."
            ) from exc
        digest = _file_sha256(part)
        if digest != spec.archive_sha256:
            raise FamilyError(
                f"{spec.archive_url} has sha256 {digest}, not the {spec.archive_sha256} this "
                "PWGui expects: the archive changed upstream. Nothing was installed."
            )
        return _install(family, part, target)
    finally:
        part.unlink(missing_ok=True)


def _install(family: PseudoFamily, archive: Path, target: Path) -> FetchReport:
    by_md5 = family.by_md5
    written: list[str] = []
    present: list[str] = []
    conflicts: list[str] = []
    ignored: list[str] = []
    try:
        with tarfile.open(archive, mode="r:*") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                handle = tar.extractfile(member)
                if handle is None:
                    continue
                data = handle.read()
                entry = by_md5.get(hashlib.md5(data).hexdigest())
                name = os.path.basename(member.name)
                if entry is None or name != entry.filename:
                    ignored.append(member.name)
                    continue
                path = target / name
                if path.exists():
                    (present if _file_md5(path) == entry.md5 else conflicts).append(name)
                    continue
                tmp = target / f".{name}.tmp"
                tmp.write_bytes(data)
                tmp.replace(path)
                written.append(name)
    except (tarfile.TarError, OSError) as exc:
        raise FamilyError(f"Could not unpack the {family.spec.label} archive: {exc}.") from None
    return FetchReport(
        family, target, tuple(written), tuple(present), tuple(conflicts), tuple(ignored)
    )


__all__ = ["FetchReport", "Progress", "default_family_dir", "fetch_family_files"]
