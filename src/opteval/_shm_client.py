"""SHM-transport client for the OptEval evaluator service.

Wire-compatible with src/evaluator/shm_evaluator.cpp on the server side.

Synchronization is busy-spin on atomic flags. This burns one CPU core per
active client while it's evaluating, in exchange for sub-microsecond round
trips. If you need a polite-CPU mode, this is the wrong client.
"""

from __future__ import annotations

import fcntl
import gc
import mmap
import os
import time
from typing import Optional

from . import _shm_protocol as proto
from .client import (
    BoundsPenalty,
    DIMENSION_MISMATCH,
    OUT_OF_BOUND_VIOLATION,
    PLUGIN_RUNTIME_ERROR,
    UNSUPPORTED_PLUGIN_ID,
    ViolationPenalty,
)


def _open_and_map(path: str, size: int, *, create: bool) -> tuple[mmap.mmap, int]:
    """Open `path` and mmap `size` bytes RW. Returns (mmap_obj, fd)."""
    flags = os.O_RDWR | (os.O_CREAT if create else 0)
    fd = os.open(path, flags, 0o600)
    if create:
        os.ftruncate(fd, size)
    buf = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    return buf, fd


class ShmEvalClient:
    """One Evaluate session over POSIX shared memory.

    Mirrors :class:`opteval.EvalClient`'s public surface. ``shm_id`` must match
    the server's ``evaluator.shm_id`` config value.
    """

    def __init__(
        self,
        plugin_id: str,
        eval_id: str = "",
        shm_id: str = "opteval_evaluator",
        penalty_handler: Optional[BoundsPenalty] = None,
        connect_timeout: float = 5.0,
    ):
        self.plugin_id = plugin_id
        self.eval_id = eval_id
        self.shm_id = shm_id
        self.penalty_handler = penalty_handler or ViolationPenalty()
        self.connect_timeout = connect_timeout

        self._session_buf: Optional[mmap.mmap] = None
        self._session_path: Optional[str] = None
        self._session: Optional[proto.SessionRegion] = None
        self._session_fd: Optional[int] = None

    # -- session lifecycle ---------------------------------------------------

    def __enter__(self) -> "ShmEvalClient":
        connect_path = f"/dev/shm/{self.shm_id}_connect"
        connect_buf, connect_fd = _open_and_map(connect_path, proto.CONNECT_SIZE, create=False)
        try:
            # Serialize handshake across competing clients.
            fcntl.flock(connect_fd, fcntl.LOCK_EX)
            try:
                connect = proto.ConnectRegion.from_buffer(connect_buf)
                try:
                    # Previous client may have just cleared client_request and
                    # released the flock before the server got around to
                    # clearing server_ack. Drain that residue first so we
                    # don't read it as our own ack.
                    deadline_drain = time.monotonic() + self.connect_timeout
                    while connect.server_ack != 0:
                        if time.monotonic() > deadline_drain:
                            raise TimeoutError(
                                "SHM evaluator did not clear stale server_ack "
                                f"within {self.connect_timeout}s"
                            )
                        time.sleep(0)

                    connect.plugin_id = self.plugin_id.encode("utf-8")[: proto.PLUGIN_ID_LEN - 1]
                    connect.eval_id = self.eval_id.encode("utf-8")[: proto.EVAL_ID_LEN - 1]
                    connect.session_name = b""
                    connect.session_error = b""
                    connect.session_status = 0
                    connect.client_request = 1

                    deadline = time.monotonic() + self.connect_timeout
                    while connect.server_ack == 0:
                        if time.monotonic() > deadline:
                            connect.client_request = 0
                            raise TimeoutError(
                                f"SHM evaluator did not answer within "
                                f"{self.connect_timeout}s at {connect_path}"
                            )
                        time.sleep(0)

                    status = connect.session_status
                    session_name = connect.session_name.decode("utf-8", errors="replace")
                    session_error = connect.session_error.decode("utf-8", errors="replace")

                    connect.client_request = 0
                finally:
                    # Drop the ctypes view before the underlying mmap is closed.
                    del connect
            finally:
                fcntl.flock(connect_fd, fcntl.LOCK_UN)
        finally:
            connect_buf.close()
            os.close(connect_fd)

        if status != 0 or not session_name:
            raise RuntimeError(
                f"SHM evaluator refused session: {session_error or 'unknown error'}"
            )

        self._session_path = f"/dev/shm/{session_name}"
        sess_buf, sess_fd = _open_and_map(self._session_path, proto.SESSION_SIZE, create=False)
        # Hold a shared lock on the session file for the whole session. The
        # server probes it with LOCK_EX|LOCK_NB; if this process dies the lock
        # drops and the server reclaims the session instead of spinning.
        fcntl.flock(sess_fd, fcntl.LOCK_SH)
        self._session_fd = sess_fd
        self._session_buf = sess_buf
        self._session = proto.SessionRegion.from_buffer(sess_buf)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._session is not None:
            self._session.shutdown = 1
            # Wait (bounded) for the server to flush the run log and ack, so a
            # GetPlotData issued right after this sees a complete run (A9).
            deadline = time.monotonic() + self.connect_timeout
            while (self._session.closed_ack == 0
                   and time.monotonic() < deadline):
                time.sleep(0)
        # Drop the ctypes view before closing the underlying buffer.
        self._session = None
        if self._session_buf is not None:
            try:
                self._session_buf.close()
            except BufferError:
                # The in-flight exception's traceback holds frame locals that
                # are still keeping a buffer view of the mmap alive. We can't
                # force those locals to release here; leak the mmap and let
                # the GC close it once the traceback unwinds. Try one gc pass
                # first in case it's just deferred cleanup.
                gc.collect()
                try:
                    self._session_buf.close()
                except BufferError:
                    pass
            self._session_buf = None
        if self._session_fd is not None:
            try:
                fcntl.flock(self._session_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(self._session_fd)
            self._session_fd = None

    # -- one evaluation ------------------------------------------------------

    def evaluate(self, vector, gradient: bool = False):
        """Evaluate one point; see :meth:`opteval.EvalClient.evaluate`.

        With ``gradient=True`` returns ``(value, grad)`` where ``grad`` is the
        gradient list, or ``None`` when unavailable (plugin exposes none, or
        the point was out of bounds).
        """
        if hasattr(vector, "tolist"):
            vector = vector.tolist()
        n = len(vector)
        if n > proto.MAX_DIM:
            raise ValueError(f"vector length {n} exceeds MAX_DIM={proto.MAX_DIM}")
        assert self._session is not None, "ShmEvalClient used outside of context manager"

        # Write request payload first, then publish via request_ready=1.
        sess = self._session
        sess.dim = n
        sess.want_gradient = 1 if gradient else 0
        # ctypes array slice assign is the fast path; falls back to a per-element
        # loop only for general iterables.
        try:
            sess.values[:n] = vector
        except TypeError:
            for i, x in enumerate(vector):
                sess.values[i] = float(x)
        sess.request_ready = 1

        # Spin until the server publishes a response.
        while sess.response_ready == 0:
            pass

        status = sess.status
        value = sess.value
        grad = list(sess.gradient[:n]) if (gradient and sess.has_gradient) else None
        sess.response_ready = 0

        if status & DIMENSION_MISMATCH:
            raise ValueError("Dimension mismatch")
        if status & UNSUPPORTED_PLUGIN_ID:
            raise ValueError(f"Unsupported plugin id: {self.plugin_id}")
        if status & PLUGIN_RUNTIME_ERROR:
            raise RuntimeError("Plugin runtime error")
        if status & OUT_OF_BOUND_VIOLATION:
            # On OOB the server fills `violation[:dim]` with the per-coordinate
            # distance outside the box (all zeros if the plugin has no bounds).
            violation = list(sess.violation[:n])
            penalty = self.penalty_handler(vector, violation)
            return (penalty, None) if gradient else penalty
        return (value, grad) if gradient else value

    def __call__(self, vector, gradient: bool = False):
        return self.evaluate(vector, gradient=gradient)
