# SPDX-License-Identifier: GPL-3.0-or-later
"""Jobs dock: the local job queue, live pw.x output of the selected job, Stop, Monitor and Open
Folder. The monitor (a document tab with plots) opens with Monitor or a double-click."""

from __future__ import annotations

from PySide6.QtCore import QModelIndex, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from pwgui.gui.jobs import Job, JobManager
from pwgui.gui.theme import monospace_font

COLUMNS = ("Name", "Status", "Cluster", "Result", "Started", "Elapsed", "Work directory")
STATUS_TEXT = {
    "queued": "Queued",
    "running": "Running",
    "done": "Done",
    "failed": "Failed",
    "cancelled": "Stopped",
    "timeout": "Timed out",
    "interrupted": "Interrupted",
    "error": "Error",
}


def status_text(job: Job) -> str:
    """The Status column: a cluster job shows Slurm's queue and a lost connection."""
    text = STATUS_TEXT[job.status]
    if job.remote is not None and job.status == "running":
        if job.disconnected:
            return "Running (disconnected)"
        if job.message.startswith("queued"):
            return "Queued on cluster"
    return text


def ask_delete_remote(parent: QWidget | None, job: Job) -> bool:
    """Confirm deleting a job's remote directory (tests patch this)."""
    remote = job.remote
    if remote is None:
        return False
    answer = QMessageBox.question(
        parent,
        "Delete Remote Files",
        f"Delete {remote.submission.remote_dir} on {remote.profile.host}?\n\n"
        "The local copy stays. This cannot be undone.",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return answer == QMessageBox.StandardButton.Yes


def elapsed_text(seconds: float | None) -> str:
    if seconds is None:
        return ""
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


class JobsPanel(QWidget):
    monitor_requested = Signal(object)  # Job
    resume_requested = Signal(object)  # Job
    retry_requested = Signal(object)  # Job

    def __init__(self, parent: QWidget | None = None, manager: JobManager | None = None) -> None:
        super().__init__(parent)
        self.manager: JobManager | None = None
        self.model = QStandardItemModel(0, len(COLUMNS), self)
        self.model.setHorizontalHeaderLabels(list(COLUMNS))
        self.table = QTableView(self)
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setAccessibleName("Jobs")
        self.empty = QLabel("No jobs yet. Runs started from a calculation appear here.", self)
        self.empty.setProperty("role", "muted")

        self.stop_button = QPushButton("Stop", self)
        self.stop_button.setToolTip("Stop the selected job (terminates pw.x and its MPI ranks)")
        self.resume_button = QPushButton("Resume", self)
        self.resume_button.setToolTip(
            "Run the steps that did not finish; ph.x continues where it stopped"
        )
        self.retry_button = QPushButton("Retry with Changes…", self)
        self.retry_button.setToolTip(
            "Change the settings of a stopped workflow; finished steps they leave alone are kept"
        )
        self.monitor_button = QPushButton("Monitor", self)
        self.monitor_button.setToolTip("Open the selected job's live monitor: plots and tables")
        self.open_button = QPushButton("Open Folder", self)
        self.open_button.setToolTip("Open the selected job's work directory")
        self.connect_button = QPushButton("Connect", self)
        self.connect_button.setToolTip("Log in to the job's cluster again")
        self.fetch_button = QPushButton("Fetch", self)
        self.fetch_button.setToolTip("Download the job's directory (wavefunctions stay there)")
        self.delete_remote_button = QPushButton("Delete Remote Files", self)
        self.delete_remote_button.setToolTip("Delete the finished job's directory on the cluster")
        self.output = QPlainTextEdit(self)
        self.output.setReadOnly(True)
        self.output.setFont(monospace_font())
        self.output.setMaximumBlockCount(5000)
        self.output.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.output.setAccessibleName("Output of the selected job")
        self.output.setPlaceholderText("Select a job to see its pw.x output.")

        left = QWidget(self)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.empty)
        left_layout.addWidget(self.table, 1)
        buttons = QHBoxLayout()
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.resume_button)
        buttons.addWidget(self.retry_button)
        buttons.addWidget(self.monitor_button)
        buttons.addWidget(self.open_button)
        buttons.addWidget(self.connect_button)
        buttons.addWidget(self.fetch_button)
        buttons.addWidget(self.delete_remote_button)
        buttons.addStretch(1)
        left_layout.addLayout(buttons)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(left)
        splitter.addWidget(self.output)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(splitter)

        self._rows: dict[int, int] = {}  # job id → row
        self._jobs: dict[int, Job] = {}
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)
        self.stop_button.clicked.connect(self.stop_selected)
        self.resume_button.clicked.connect(self.resume_selected)
        self.retry_button.clicked.connect(self.retry_selected)
        self.open_button.clicked.connect(self.open_selected)
        self.monitor_button.clicked.connect(self.monitor_selected)
        self.connect_button.clicked.connect(lambda: self._cluster_action("connect"))
        self.fetch_button.clicked.connect(lambda: self._cluster_action("fetch"))
        self.delete_remote_button.clicked.connect(lambda: self._cluster_action("delete"))
        self.table.doubleClicked.connect(lambda _index: self.monitor_selected())
        self.table.selectionModel().currentRowChanged.connect(self._on_selection)
        self._update_buttons()
        if manager is not None:
            self.attach(manager)

    def attach(self, manager: JobManager) -> None:
        self.manager = manager
        manager.job_added.connect(self._on_added)
        manager.job_changed.connect(self._on_changed)
        manager.job_output.connect(self._on_output)

    # ------------------------------------------------------------------ model updates
    def _on_added(self, job: Job) -> None:
        row = self.model.rowCount()
        items = [QStandardItem() for _ in COLUMNS]
        self.model.appendRow(items)
        self._rows[job.id] = row
        self._jobs[job.id] = job
        self._fill(job)
        self.empty.hide()
        self.table.selectRow(row)

    def _on_changed(self, job: Job) -> None:
        self._fill(job)
        running = any(j.status == "running" for j in self._jobs.values())
        if running and not self._timer.isActive():
            self._timer.start()
        elif not running:
            self._timer.stop()
        if job is self.selected_job() and job.finished and job.results is not None:
            self.output.appendPlainText("")
            for line in job.results.summary_lines():
                self.output.appendPlainText(f"# {line}")
        self._update_buttons()

    def _on_output(self, job: Job, line: str) -> None:
        if self.manager is not None:
            self.manager.record_output(job, line)
        if job is self.selected_job():
            self.output.appendPlainText(line)

    def _fill(self, job: Job) -> None:
        row = self._rows[job.id]
        values = [
            job.name,
            status_text(job),
            job.cluster_text,
            job.message,
            job.started.strftime("%H:%M:%S") if job.started else "",
            elapsed_text(job.elapsed()),
            str(job.workdir),
        ]
        for col, text in enumerate(values):
            item = self.model.item(row, col)
            item.setText(text)
            item.setToolTip(job.message if col == 3 else text)

    def _tick(self) -> None:
        for job in self._jobs.values():
            if job.status == "running":
                self.model.item(self._rows[job.id], 5).setText(elapsed_text(job.elapsed()))

    # ------------------------------------------------------------------ selection / actions
    def selected_job(self) -> Job | None:
        index = self.table.currentIndex()
        if not index.isValid():
            return None
        for job_id, row in self._rows.items():
            if row == index.row():
                return self._jobs[job_id]
        return None

    def _on_selection(self, current: QModelIndex, _previous: QModelIndex) -> None:
        job = self.selected_job()
        self.output.clear()
        if job is not None:
            self.output.setPlainText("\n".join(job.output))
            if job.finished and job.results is not None:
                self.output.appendPlainText("")
                for line in job.results.summary_lines():
                    self.output.appendPlainText(f"# {line}")
        self._update_buttons()

    def _update_buttons(self) -> None:
        job = self.selected_job()
        self.stop_button.setEnabled(job is not None and not job.finished)
        self.resume_button.setEnabled(job is not None and job.resumable)
        self.retry_button.setEnabled(job is not None and job.resumable)
        self.monitor_button.setEnabled(job is not None and job.status != "queued")
        self.open_button.setEnabled(job is not None and job.workdir.exists())
        remote = job is not None and job.remote is not None
        for button in (self.connect_button, self.fetch_button, self.delete_remote_button):
            button.setVisible(remote)
        if job is not None and remote:
            self.connect_button.setEnabled(job.disconnected)
            self.fetch_button.setEnabled(True)
            self.delete_remote_button.setEnabled(job.finished)

    def _cluster_action(self, action: str) -> None:
        job = self.selected_job()
        if job is None or self.manager is None or job.remote is None:
            return
        if action == "connect":
            self.manager.connect_cluster(job)
        elif action == "fetch":
            self.manager.fetch_remote(job)
        elif action == "delete" and ask_delete_remote(self, job):
            self.manager.delete_remote_files(job)

    def stop_selected(self) -> None:
        job = self.selected_job()
        if job is not None and self.manager is not None:
            self.manager.stop(job)

    def resume_selected(self) -> None:
        job = self.selected_job()
        if job is not None and job.resumable:
            self.resume_requested.emit(job)

    def retry_selected(self) -> None:
        job = self.selected_job()
        if job is not None and job.resumable:
            self.retry_requested.emit(job)

    def monitor_selected(self) -> None:
        job = self.selected_job()
        if job is not None and job.status != "queued":
            self.monitor_requested.emit(job)

    def open_selected(self) -> None:
        job = self.selected_job()
        if job is not None and job.workdir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(job.workdir)))


__all__ = ["STATUS_TEXT", "JobsPanel", "ask_delete_remote", "elapsed_text", "status_text"]
