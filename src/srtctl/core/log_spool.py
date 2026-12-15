# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Step logs on the orchestrator's local disk during the run (``output.spool_dir``).

srun opens a literal ``--output`` path on the host that runs ``srun``, which is
the orchestrator's node; only a name containing ``%t``, ``%n`` or ``%N`` is
opened on the node running the task. Every step log the orchestrator launches
is therefore written by an ``srun`` client on one host. When that path is on a
shared filesystem and a write stalls, the step's output backs up into its pipe
and the process writing it (a frontend, a worker) blocks.

While a spool is active, ``redirect_output`` sends each literal ``--output``
under the log directory to the same relative path under a local directory on
that host. A background thread appends what each local file gained since the
previous pass to its usual path in the log directory, so the log directory
keeps the same file names and fills in with a delay of one pass. ``close``
runs a final pass at teardown and removes what it copied.

In-job code that reads a step log while the run is live (fatal-marker scans,
readiness log probes, one-shot probe steps) reads ``live_path(path)``. After
``close``, and with no spool, ``live_path`` returns ``path`` unchanged.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

SYNC_INTERVAL_SECONDS = 30.0
_COPY_CHUNK_BYTES = 1 << 20

_active: LogSpool | None = None


@dataclass
class _Copied:
    inode: int
    offset: int


class LogSpool:
    """Spools the step logs under ``log_dir`` to ``local_dir`` and copies them back.

    One per job, owned by the orchestrator: ``start`` before the first launch,
    ``close`` after the last long-running step stopped and before anything reads
    the log directory for the final results.
    """

    def __init__(self, log_dir: Path, local_dir: Path, *, interval_seconds: float = SYNC_INTERVAL_SECONDS) -> None:
        self.log_dir = Path(os.path.abspath(log_dir))
        self.local_dir = Path(os.path.abspath(local_dir))
        if self.local_dir.is_relative_to(self.log_dir):
            raise ValueError(f"output.spool_dir must be outside the log directory {self.log_dir}, got {self.local_dir}")
        self.interval_seconds = interval_seconds
        self._copied: dict[Path, _Copied] = {}
        self._warned: set[Path] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Create the local directory, route launches through it, and start the copy thread."""
        global _active
        self.local_dir.mkdir(parents=True, exist_ok=True)
        _active = self
        self._thread = threading.Thread(target=self._run, name="log-spool-sync", daemon=True)
        self._thread.start()
        logger.info(
            "output.spool_dir: step logs go to %s, copied into %s every %.0f s",
            self.local_dir,
            self.log_dir,
            self.interval_seconds,
        )

    def close(self) -> None:
        """Stop routing launches here, copy what is left, and remove every fully copied local file."""
        global _active
        if _active is self:
            _active = None
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        failed = set(self.sync())
        with self._lock:
            for local in self._local_files():
                state = self._copied.get(local.relative_to(self.local_dir))
                if local in failed or state is None:
                    continue
                try:
                    if local.stat().st_size == state.offset:
                        local.unlink()
                except OSError:
                    continue
            directories = sorted(p for p in self.local_dir.rglob("*") if p.is_dir()) if self.local_dir.is_dir() else []
            for directory in [*reversed(directories), self.local_dir]:
                with contextlib.suppress(OSError):  # missing, or not empty because something was left behind
                    directory.rmdir()
        left = self._local_files()
        if left:
            logger.error(
                "output.spool_dir: %d step log(s) could not be copied into %s and stay in %s",
                len(left),
                self.log_dir,
                self.local_dir,
            )
        else:
            logger.info("output.spool_dir: step logs copied into %s", self.log_dir)

    def redirect(self, output: str) -> str:
        """Where srun writes ``output``: the local counterpart of a literal path in the log directory."""
        if "%" in output:  # a filename pattern; %t/%n/%N ones are written on the task's node
            return output
        rel = self._relative(Path(output))
        if rel is None:
            return output
        local = self.local_dir / rel
        local.parent.mkdir(parents=True, exist_ok=True)  # srun does not create the directory of --output
        return str(local)

    def live(self, path: Path) -> Path:
        """The file srun is writing for ``path``."""
        rel = self._relative(path)
        return path if rel is None else self.local_dir / rel

    def rename(self, src: Path, dst: Path) -> None:
        """Rename a step log and its copy in the log directory, keeping what was copied."""
        src_rel, dst_rel = self._relative(src), self._relative(dst)
        if src_rel is None or dst_rel is None:
            src.replace(dst)
            return
        with self._lock:
            (self.local_dir / src_rel).replace(self.local_dir / dst_rel)
            state = self._copied.pop(src_rel, None)
            if state is None:
                return
            try:
                (self.log_dir / src_rel).replace(self.log_dir / dst_rel)
            except OSError as exc:
                # The next pass copies dst whole; src's copy keeps the previous life.
                logger.warning("output.spool_dir: could not rename %s in %s: %s", src_rel, self.log_dir, exc)
                return
            self._copied[dst_rel] = state

    def sync(self) -> list[Path]:
        """Append what each local file gained since the previous pass to its copy; return the ones that failed."""
        failed: list[Path] = []
        with self._lock:
            for local in self._local_files():
                rel = local.relative_to(self.local_dir)
                try:
                    self._copy(local, rel)
                except OSError as exc:
                    failed.append(local)
                    if rel not in self._warned:
                        self._warned.add(rel)
                        logger.warning("output.spool_dir: could not copy %s into %s: %s", local, self.log_dir, exc)
        return failed

    def _copy(self, local: Path, rel: Path) -> None:
        with local.open("rb") as src:
            st = os.fstat(src.fileno())
            state = self._copied.get(rel)
            truncate = False
            if state is None or state.inode != st.st_ino:
                # A new file is appended whole: srun opens --output in append mode, so a requeued job
                # (same job ID, same log directory) adds to the previous attempt's log the same way.
                state = _Copied(st.st_ino, 0)
            elif st.st_size < state.offset:
                state, truncate = _Copied(st.st_ino, 0), True
            elif st.st_size == state.offset:
                return
            self._copied[rel] = state
            dest = self.log_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("wb" if truncate else "ab") as out:
                src.seek(state.offset)
                remaining = st.st_size - state.offset
                while remaining > 0:
                    chunk = src.read(min(remaining, _COPY_CHUNK_BYTES))
                    if not chunk:
                        break
                    out.write(chunk)
                    state.offset += len(chunk)
                    remaining -= len(chunk)
        self._warned.discard(rel)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                self.sync()
            except Exception:
                logger.exception("output.spool_dir: copy pass failed")

    def _relative(self, path: Path) -> Path | None:
        try:
            return Path(os.path.abspath(path)).relative_to(self.log_dir)
        except ValueError:
            return None

    def _local_files(self) -> list[Path]:
        if not self.local_dir.is_dir():  # start() could not create it, or close() removed it
            return []
        return sorted(p for p in self.local_dir.rglob("*") if p.is_file())


def redirect_output(output: str | None) -> str | None:
    """The ``--output`` srun should get for ``output`` (``start_srun_process`` and the mock's stand-in call this)."""
    spool = _active
    return output if spool is None or output is None else spool.redirect(output)


def live_path(path: Path) -> Path:
    """The file to read for the live content of the step log ``path``."""
    spool = _active
    return path if spool is None else spool.live(path)


def rename_log(src: Path, dst: Path) -> None:
    """Rename the step log ``src`` to ``dst`` (and its copy in the log directory when spooled)."""
    spool = _active
    if spool is None:
        src.replace(dst)
    else:
        spool.rename(src, dst)
