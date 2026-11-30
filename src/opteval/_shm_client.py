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
    ARCHIVE_FAILED,
    BoundsPenalty,
    DIMENSION_MISMATCH,
    OUT_OF_BOUND_VIOLATION,
    PLUGIN_RUNTIME_ERROR,
    ProblemInfo,
    UNSUPPORTED_PLUGIN_ID,
    ViolationPenalty,
    _SLOT_RETRY,
    _slot_notice,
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
    """Evaluation session with the Evaluator over shared memory.

    Same interface as :class:`EvalClient`, for a server started with
    ``transport: "shm"`` on the same machine. Much faster than gRPC for cheap
    objectives; the session busy-waits for answers, so it keeps one CPU core
    busy while the algorithm evaluates.

    Example::

        with oe.ShmEvalClient("sphere") as client:
            print(client.info.dimension, client.evaluate([0.0] * 10))

    Args:
        problem_id: Id of the task in the server's problem catalog, e.g.
            ``"f8"``.
        eval_id: Experiment id from :func:`create_session`. Empty: the
            evaluations are not archived.
        shm_id: The server's ``evaluator.shm_id`` setting.
        penalty_handler: Value for points outside the domain; defaults to
            :class:`ViolationPenalty`.
        connect_timeout: Seconds to wait for the server when opening and
            closing the session.
        run_index: Number of this run within its task; the run is stored as
            ``run_<run_index>`` if that number is free.
        seed: Random seed used by this run; stored in the run manifest.
        wait_for_slot: If the server is at its session limit, wait for a free
            slot instead of failing.

    Attributes:
        info: :class:`ProblemInfo` of the task, set when the session opens.
    """

    def __init__(
        self,
        problem_id: str,
        eval_id: str = "",
        shm_id: str = "opteval_evaluator",
        penalty_handler: Optional[BoundsPenalty] = None,
        connect_timeout: float = 5.0,
        run_index: Optional[int] = None,
        seed: Optional[int] = None,
        wait_for_slot: bool = False,
    ):
        self.problem_id = problem_id
        self.eval_id = eval_id
        self.shm_id = shm_id
        self.penalty_handler = penalty_handler or ViolationPenalty()
        self.connect_timeout = connect_timeout
        # Recorded in the run's manifest; run_index also fixes the run number.
        self.run_index = run_index
        self.seed = seed
        # At the server's session limit: wait for a slot instead of failing.
        self.wait_for_slot = wait_for_slot
        self.info: Optional[ProblemInfo] = None
        self._server_pid: Optional[int] = None

        self._session_buf: Optional[mmap.mmap] = None
        self._session_path: Optional[str] = None
        self._session: Optional[proto.SessionRegion] = None
        self._session_fd: Optional[int] = None

    # -- session lifecycle ---------------------------------------------------

    def _handshake(self):
        """One session request; returns (status, session_name, error)."""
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

                    connect.problem_id = self.problem_id.encode("utf-8")[: proto.PROBLEM_ID_LEN - 1]
                    connect.eval_id = self.eval_id.encode("utf-8")[: proto.EVAL_ID_LEN - 1]
                    connect.session_name = b""
                    connect.session_error = b""
                    connect.session_status = 0
                    connect.run_index = -1 if self.run_index is None else int(self.run_index)
                    connect.has_seed = 0 if self.seed is None else 1
                    connect.seed = 0 if self.seed is None else int(self.seed)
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

        return status, session_name, session_error

    def __enter__(self) -> "ShmEvalClient":
        """Open the session and read the task description into :attr:`info`.

        Raises:
            RuntimeError: The server refused the session.
            TimeoutError: The server did not answer within ``connect_timeout``.
        """
        started = time.monotonic()
        notified = False
        while True:
            status, session_name, session_error = self._handshake()
            if status == proto.SESSION_LIMIT and self.wait_for_slot:
                notified = _slot_notice(self.problem_id,
                                        time.monotonic() - started, notified)
                time.sleep(_SLOT_RETRY)
                continue
            break
        if status != proto.SESSION_OK or not session_name:
            raise RuntimeError(
                f"SHM evaluator refused session: {session_error or 'unknown error'}"
            )

        # Session regions are named <shm_id>_session_<server pid>_<n>.
        try:
            self._server_pid = int(session_name.rsplit("_", 2)[1])
        except (IndexError, ValueError):
            self._server_pid = None

        self._session_path = f"/dev/shm/{session_name}"
        sess_buf, sess_fd = _open_and_map(self._session_path, proto.SESSION_SIZE, create=False)
        fcntl.flock(sess_fd, fcntl.LOCK_SH)
        self._session_fd = sess_fd
        self._session_buf = sess_buf
        self._session = proto.SessionRegion.from_buffer(sess_buf)

        sess = self._session
        flags = sess.info_flags
        self.info = ProblemInfo(
            problem_id=self.problem_id,
            plugin=sess.info_plugin.decode("utf-8", errors="replace"),
            name=sess.info_name.decode("utf-8", errors="replace") or self.problem_id,
            description=sess.info_description.decode("utf-8", errors="replace"),
            dimension=int(sess.info_dim),
            lower=float(sess.info_min_bound),
            upper=float(sess.info_max_bound),
            optimum=(float(sess.info_optimum)
                     if flags & proto.INFO_HAS_OPTIMUM else None),
            has_gradient=bool(flags & proto.INFO_HAS_GRADIENT),
        )
        return self

    def _server_alive(self) -> bool:
        """False once the server process is gone (it cannot answer any more)."""
        if self._server_pid is None:
            return True
        try:
            with open(f"/proc/{self._server_pid}/stat") as f:
                # "<pid> (<comm>) <state> ..."; Z = exited, not yet reaped.
                return f.read().rsplit(")", 1)[1].split()[0] != "Z"
        except (OSError, IndexError):
            return False

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Close the session; the run is archived as complete.

        Raises:
            RuntimeError: The server could not archive the run completely or did
                not confirm the close.
        """
        close_error = None
        if self._session is not None:
            self._session.shutdown = 1
            # Wait (bounded) for the server to flush the run log and ack, so a
            # GetPlotData issued right after this sees a complete run (A9).
            deadline = time.monotonic() + self.connect_timeout
            while (self._session.closed_ack == 0
                   and time.monotonic() < deadline
                   and self._server_alive()):
                time.sleep(0)
            if self._session.closed_ack == 0:
                close_error = (f"SHM evaluator did not confirm the session close "
                               f"within {self.connect_timeout}s")
            elif self._session.close_status != 0:
                close_error = ("run could not be archived completely; it is "
                               "stored as incomplete")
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
        # Don't mask an exception already propagating out of the with-block.
        if close_error is not None and exc_type is None:
            raise RuntimeError(close_error)

    # -- one evaluation ------------------------------------------------------

    def evaluate(self, vector, gradient: bool = False):
        """Evaluate the objective at one point; see :meth:`EvalClient.evaluate`.

        Args:
            vector: The point, as a list or NumPy array of length
                ``info.dimension``.
            gradient: Also return the gradient of the objective at the point.

        Returns:
            The objective value (or the penalty for a point outside the domain);
            with ``gradient=True`` a tuple ``(value, grad)``.

        Raises:
            ValueError: The point has the wrong dimension or more than 4096
                coordinates.
            RuntimeError: The session was aborted (archiving failed, the server
                shut down or disappeared).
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

        # Spin until the server publishes a response. A server that ends the
        # session instead (shutdown) sets closed_ack without answering.
        spins = 0
        while sess.response_ready == 0:
            if sess.closed_ack:
                raise RuntimeError("SHM evaluator closed the session (server "
                                   "shutting down); run stored as incomplete")
            # A killed server cannot set any flag; look for the process itself
            # every few milliseconds of waiting.
            spins += 1
            if spins & 0xFFFF == 0 and not self._server_alive():
                raise RuntimeError("SHM evaluator process is gone; the run "
                                   "is not stored as complete")

        status = sess.status
        value = sess.value
        grad = list(sess.gradient[:n]) if (gradient and sess.has_gradient) else None
        sess.response_ready = 0

        if status & ARCHIVE_FAILED:
            raise RuntimeError("archivist logging failed: session aborted, "
                               "run stored as incomplete")
        if status & DIMENSION_MISMATCH:
            raise ValueError("Dimension mismatch")
        if status & UNSUPPORTED_PLUGIN_ID:
            raise ValueError(f"Unsupported problem id: {self.problem_id}")
        if status & PLUGIN_RUNTIME_ERROR:
            raise RuntimeError("Plugin runtime error")
        if status & OUT_OF_BOUND_VIOLATION:
            # On OOB the server fills `violation[:dim]` with the per-coordinate
            # distance outside the box.
            violation = list(sess.violation[:n])
            penalty = self.penalty_handler(vector, violation)
            return (penalty, None) if gradient else penalty
        return (value, grad) if gradient else value

    def __call__(self, vector, gradient: bool = False):
        """Same as :meth:`evaluate`, so the session can be passed as an objective."""
        return self.evaluate(vector, gradient=gradient)
