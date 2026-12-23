# SPDX-License-Identifier: GPL-3.0-or-later
"""Preferences → Clusters (M4 WP5): edit cluster profiles, test the login, install PWGui.

A view of :class:`~pwgui.core.remote.profiles.ClusterProfile`: every field is validated by
the profile itself, and the connection work (login, Python check, runtime install, survey)
runs in the background through core. Only Test, Install and Survey may open an interactive
login (through the askpass helper); nothing here prompts by itself.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.remote.probe import probe_remote_pw
from pwgui.core.remote.profiles import (
    DEFAULT_RUNTIME_ROOT,
    DEFAULT_WORKROOT,
    ClusterProfile,
)
from pwgui.core.remote.runtime import check_remote_python, install_runtime
from pwgui.core.remote.ssh import Connection
from pwgui.core.remote.survey import run_survey
from pwgui.errors import ConfigError, RemoteError
from pwgui.gui.askpass import askpass_command
from pwgui.gui.workers import run_in_background

NEW_NAME = "new-cluster"


def _optional(text: str) -> str | None:
    text = text.strip()
    return text or None


class ClustersPage(QWidget):
    """The profile list with an editor, plus Test / Install / Survey for the selected one."""

    changed = Signal()

    def __init__(
        self,
        clusters: Mapping[str, ClusterProfile],
        parent: QWidget | None = None,
        *,
        connection_factory: Callable[[ClusterProfile], Connection] | None = None,
    ) -> None:
        super().__init__(parent)
        self._profiles: dict[str, ClusterProfile] = dict(clusters)
        self._current: str | None = None
        self._survey_text = ""
        self._factory = connection_factory or (
            lambda profile: Connection(profile, askpass=askpass_command())
        )
        outer = QHBoxLayout(self)

        left = QVBoxLayout()
        self.list = QListWidget()
        left.addWidget(self.list, 1)
        buttons = QHBoxLayout()
        self.add_button = QPushButton("Add")
        self.remove_button = QPushButton("Remove")
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.remove_button)
        left.addLayout(buttons)
        outer.addLayout(left, 1)

        right = QVBoxLayout()
        form = QFormLayout()
        self.name = QLineEdit()
        self.host = QLineEdit()
        self.host.setPlaceholderText("ssh alias or user@host")
        self.port = QSpinBox()
        self.port.setRange(0, 65535)
        self.port.setSpecialValueText("default")
        self.workroot = QLineEdit(DEFAULT_WORKROOT)
        self.runtime_root = QLineEdit(DEFAULT_RUNTIME_ROOT)
        self.python = QLineEdit("python3")
        self.setup = QPlainTextEdit()
        self.setup.setPlaceholderText("Shell lines run before each command, e.g. module load …")
        self.setup.setFixedHeight(64)
        self.launcher = QLineEdit("srun")
        self.launcher_flag = QLineEdit("-n")
        self.partition = QLineEdit()
        self.account = QLineEdit()
        self.qos = QLineEdit()
        self.time_limit = QLineEdit("24:00:00")
        self.ranks_per_node = QSpinBox()
        self.ranks_per_node.setRange(1, 4096)
        for label, widget in (
            ("Name", self.name),
            ("Host", self.host),
            ("Port", self.port),
            ("Work root", self.workroot),
            ("Runtime root", self.runtime_root),
            ("Python", self.python),
            ("Setup lines", self.setup),
            ("Launcher", self.launcher),
            ("Launcher rank flag", self.launcher_flag),
            ("Partition", self.partition),
            ("Account", self.account),
            ("QOS", self.qos),
            ("Time limit", self.time_limit),
            ("Ranks per node", self.ranks_per_node),
        ):
            form.addRow(label, widget)
        right.addLayout(form)

        actions = QHBoxLayout()
        self.test_button = QPushButton("Test")
        self.test_button.setToolTip("Log in, then run the cluster's Python (needs ≥ 3.11)")
        self.install_button = QPushButton("Install PWGui")
        self.survey_button = QPushButton("Survey")
        self.survey_button.setToolTip("Print what the cluster offers (Python, QE, scratch, Slurm)")
        for button in (self.test_button, self.install_button, self.survey_button):
            actions.addWidget(button)
        actions.addStretch(1)
        right.addLayout(actions)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        right.addWidget(self.status)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        right.addWidget(self.output, 1)
        outer.addLayout(right, 3)

        self._refill()
        self.list.currentItemChanged.connect(self._selection_changed)
        self.add_button.clicked.connect(self.add_cluster)
        self.remove_button.clicked.connect(self.remove_cluster)
        self.test_button.clicked.connect(lambda: self._start("test"))
        self.install_button.clicked.connect(lambda: self._start("install"))
        self.survey_button.clicked.connect(lambda: self._start("survey"))
        if self.list.count():
            self.list.setCurrentRow(0)
        else:
            self._update_enabled()

    # ------------------------------------------------------------------ list handling
    def _refill(self) -> None:
        self.list.clear()
        for name in sorted(self._profiles):
            self.list.addItem(name)

    def names(self) -> list[str]:
        return [self.list.item(i).text() for i in range(self.list.count())]

    def _update_enabled(self) -> None:
        has = self._current is not None
        for widget in (
            self.name,
            self.host,
            self.port,
            self.workroot,
            self.runtime_root,
            self.python,
            self.setup,
            self.launcher,
            self.launcher_flag,
            self.partition,
            self.account,
            self.qos,
            self.time_limit,
            self.ranks_per_node,
            self.remove_button,
            self.test_button,
            self.install_button,
            self.survey_button,
        ):
            widget.setEnabled(has)

    def _selection_changed(self, item: object, _previous: object = None) -> None:
        if self._current is not None:
            try:
                self.commit()
            except ConfigError as exc:
                self._show("error", f"Error: {exc}")
        self._current = item.text() if item is not None else None  # type: ignore[attr-defined]
        profile = self._profiles.get(self._current) if self._current is not None else None
        if profile is not None:
            self._load(profile)
        self._update_enabled()

    def _load(self, profile: ClusterProfile) -> None:
        self.name.setText(profile.name)
        self.host.setText(profile.host)
        self.port.setValue(profile.port or 0)
        self.workroot.setText(profile.workroot)
        self.runtime_root.setText(profile.runtime_root)
        self.python.setText(profile.python)
        self.setup.setPlainText("\n".join(profile.setup))
        self.launcher.setText(profile.launcher)
        self.launcher_flag.setText(profile.launcher_flag)
        self.partition.setText(profile.partition or "")
        self.account.setText(profile.account or "")
        self.qos.setText(profile.qos or "")
        self.time_limit.setText(profile.time_limit)
        self.ranks_per_node.setValue(profile.ranks_per_node)

    def form_profile(self) -> ClusterProfile:
        """The profile as entered (ConfigError naming the field when it is invalid)."""
        lines = tuple(line for line in self.setup.toPlainText().splitlines() if line.strip())
        previous = self._profiles.get(self._current or "")
        return ClusterProfile(
            name=self.name.text().strip(),
            host=self.host.text().strip(),
            port=self.port.value() or None,
            workroot=self.workroot.text().strip(),
            runtime_root=self.runtime_root.text().strip(),
            setup=lines,
            python=self.python.text().strip(),
            launcher=self.launcher.text().strip(),
            launcher_flag=self.launcher_flag.text().strip(),
            partition=_optional(self.partition.text()),
            account=_optional(self.account.text()),
            qos=_optional(self.qos.text()),
            time_limit=self.time_limit.text().strip(),
            ranks_per_node=self.ranks_per_node.value(),
            poll_interval_s=previous.poll_interval_s if previous else 60,
            control_persist=previous.control_persist if previous else "8h",
        )

    def commit(self) -> None:
        """Store the form into the selected entry (renaming it if the name changed)."""
        if self._current is None:
            return
        profile = self.form_profile()
        if profile.name != self._current and profile.name in self._profiles:
            raise ConfigError(f"A cluster named {profile.name!r} already exists.")
        self._profiles.pop(self._current, None)
        self._profiles[profile.name] = profile
        if profile.name != self._current:
            # by name: while the selection changes, the current item is already the next one
            for row in range(self.list.count()):
                if self.list.item(row).text() == self._current:
                    self.list.item(row).setText(profile.name)
                    break
            self._current = profile.name
        self.changed.emit()

    def add_cluster(self) -> None:
        try:
            self.commit()
        except ConfigError as exc:
            self._show("error", f"Error: {exc}")
            return
        name = NEW_NAME
        n = 1
        while name in self._profiles:
            n += 1
            name = f"{NEW_NAME}-{n}"
        self._profiles[name] = ClusterProfile(name=name, host="login.example.org")
        self._refill()
        for row in range(self.list.count()):
            if self.list.item(row).text() == name:
                self.list.setCurrentRow(row)
        self.changed.emit()

    def remove_cluster(self) -> None:
        if self._current is None:
            return
        self._profiles.pop(self._current, None)
        self._current = None
        self._refill()
        if self.list.count():
            self.list.setCurrentRow(0)
        else:
            self._update_enabled()
        self.changed.emit()

    def profiles(self) -> dict[str, ClusterProfile]:
        """All profiles with the form's edits (ConfigError when the form is invalid)."""
        self.commit()
        return dict(self._profiles)

    # ------------------------------------------------------------------ connection actions
    def _show(self, level: str, text: str) -> None:
        self.status.setText(text)
        self.status.setProperty("role", f"issue-{level}" if level != "muted" else "muted")
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)

    def _start(self, action: str) -> None:
        try:
            profile = self.form_profile()
        except ConfigError as exc:
            self._show("error", f"Error: {exc}")
            return
        connection = self._factory(profile)
        log: list[str] = []

        def work() -> str:
            connection.connect()  # the only call that may open the interactive login
            if action == "test":
                version = check_remote_python(connection, profile)
                text = f"Connected to {profile.host}; Python {version}."
                try:
                    pw = probe_remote_pw(connection, profile)
                    return f"{text} pw.x: {pw.describe()} ({pw.executable})."
                except RemoteError as exc:
                    return f"{text} Note: {exc}"
            if action == "install":
                result = install_runtime(profile, connection, on_log=log.append)
                verb = "Installed" if result.installed else "Already installed:"
                return f"{verb} PWGui runtime {result.digest[:12]} in {result.runtime_dir}."
            survey = run_survey(connection)
            self._survey_text = survey.text
            return "Survey finished."

        def done(message: object) -> None:
            self._set_busy(False)
            self._show("info", str(message))
            if action == "survey":
                self.output.setPlainText(self._survey_text)
            elif log:
                self.output.setPlainText("\n".join(log))

        def failed(exc: BaseException) -> None:
            self._set_busy(False)
            self._show("error", f"Error: {exc}")

        self._set_busy(True)
        self._show("muted", f"{action.capitalize()} on {profile.name}…")
        run_in_background(work, done, failed, owner=self)

    def _set_busy(self, busy: bool) -> None:
        for button in (self.test_button, self.install_button, self.survey_button):
            button.setEnabled(not busy)
