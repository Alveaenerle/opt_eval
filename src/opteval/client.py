"""Client library of the OptEval platform (implementation module).

Import the public API from the package: ``import opteval as oe``.
"""

from __future__ import annotations

import multiprocessing
import os
import queue
import time
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence

import grpc

from ._proto import (
    archivist_pb2,
    archivist_pb2_grpc,
    evaluator_pb2,
    evaluator_pb2_grpc,
)


# Status flag bits — mirrors eval::StatusFlag in evaluator.hpp.
NAN_VALUE_RETURNED = 1 << 0
BUDGET_EXHAUSTED = 1 << 1
TARGET_REACHED = 1 << 2
EVALUATION_DENIED = 1 << 3
DIMENSION_MISMATCH = 1 << 4
OUT_OF_BOUND_VIOLATION = 1 << 5
PLUGIN_RUNTIME_ERROR = 1 << 6
UNSUPPORTED_PLUGIN_ID = 1 << 7
# SHM only: the run could not be archived; the session was aborted (gRPC ends
# the stream with UNAVAILABLE instead).
ARCHIVE_FAILED = 1 << 8


@dataclass(frozen=True)
class ProblemInfo:
    """Description of an optimization task from the server's problem catalog.

    Available as ``client.info`` once a session is open. Use it to adapt the
    algorithm to the task instead of hard-coding the dimension or the domain.

    Attributes:
        problem_id: Id of the task in the catalog, e.g. ``"f8"``.
        plugin: Plugin file that computes the objective, e.g. ``"f8.so"``.
            Several tasks can share one plugin (e.g. in other dimensions).
        name: Display name; the id if the catalog gives none.
        description: One-line description; may be empty.
        dimension: Number of coordinates of a point.
        lower: Lower box bound, the same for all coordinates.
        upper: Upper box bound, the same for all coordinates.
        optimum: Global minimum value of the objective, or ``None`` if the
            catalog does not give it. Needed for the fixed-target view
            (runtime ECDF, ERT).
        has_gradient: Whether ``evaluate(x, gradient=True)`` returns a gradient.
    """
    problem_id: str
    plugin: str
    name: str
    description: str
    dimension: int
    lower: float
    upper: float
    optimum: Optional[float]
    has_gradient: bool


# How often a client that waits for a free session slot asks again [s].
_SLOT_RETRY = 0.1


def _slot_notice(problem_id: str, waited: float, notified: bool) -> bool:
    """Say once that the server is at its session limit."""
    if not notified and waited > 5.0:
        print(f"[opteval] {problem_id}: server is at its session limit, "
              "waiting for a free slot")
        return True
    return notified


class BoundsPenalty:
    """Base class for the value returned for a point outside the domain.

    The server does not evaluate such a point; the client calls the penalty
    handler instead and returns its result to the algorithm. Subclass it and
    implement :meth:`__call__` to define your own penalty.
    """
    def __call__(self, vector, violation) -> float:
        """Return the penalty value for an out-of-bounds point.

        Args:
            vector: The point that was submitted, as a list of floats.
            violation: Per-coordinate distance outside the box as reported by the
                server (0 for coordinates inside it).

        Returns:
            The value handed to the algorithm instead of the objective value.
        """
        raise NotImplementedError


class FlatPenalty(BoundsPenalty):
    """Constant penalty for every out-of-bounds point.

    Simple, but it gives the algorithm no hint where the domain is, and
    methods such as CMA-ES may stop early on the resulting flat landscape.
    Prefer :class:`ViolationPenalty`.

    Args:
        penalty_value: The value returned for any point outside the domain.
    """
    def __init__(self, penalty_value: float = 1e10):
        self.penalty_value = penalty_value

    def __call__(self, vector, violation) -> float:
        """Return ``penalty_value``; the arguments are ignored."""
        return float(self.penalty_value)


class QuadraticPenalty(BoundsPenalty):
    """Penalty growing with the distance from a fixed centre point.

    Returns ``penalty_factor * sum((x_i - center_offset) ** 2)``. It needs no
    bound information from the server, but it also ignores how far the point
    actually is from the domain.

    Args:
        penalty_factor: Multiplier of the squared distance.
        center_offset: Coordinate value of the centre point, the same for all
            coordinates.
    """
    def __init__(
        self,
        penalty_factor: float = 1e6,
        center_offset: float = 0.0,
    ):
        self.penalty_factor = penalty_factor
        self.center_offset = center_offset

    def __call__(self, vector, violation) -> float:
        """Return the penalty for ``vector``; ``violation`` is ignored."""
        distance_sq = sum((x - self.center_offset) ** 2 for x in vector)
        return float(self.penalty_factor * distance_sq)


class ViolationPenalty(BoundsPenalty):
    """Penalty growing with the distance from the domain (the default).

    Returns ``base + factor * sum(v_i ** 2)``, where ``v_i`` is how far
    coordinate *i* lies outside the box, as reported by the server. ``base``
    keeps every infeasible point worse than any feasible one (if it exceeds the
    largest objective value), and the quadratic part points the algorithm back
    towards the domain. If the violation is not available the penalty is
    ``base``.

    Args:
        base: Constant part of the penalty.
        factor: Multiplier of the squared violation.
    """
    def __init__(self, base: float = 1e6, factor: float = 1e6):
        self.base = base
        self.factor = factor

    def __call__(self, vector, violation) -> float:
        """Return the penalty for ``vector`` given its ``violation``."""
        if not violation:  # empty: bounds unknown -> flat fallback
            return float(self.base)
        magnitude = sum(d * d for d in violation)
        return float(self.base + self.factor * magnitude)


class EvalClient:
    """Evaluation session with the Evaluator over gRPC.

    One session corresponds to one run of an algorithm on one task. Open it
    with a ``with`` statement and call :meth:`evaluate` inside. Normally you do
    not create sessions yourself: :func:`run_suite` opens one per run and
    passes it to the algorithm. :class:`ShmEvalClient` has the same interface
    for the shared-memory transport.

    Example::

        with oe.EvalClient("sphere") as client:
            print(client.info.dimension, client.evaluate([0.0] * 10))

    Args:
        problem_id: Id of the task in the server's problem catalog, e.g.
            ``"f8"``.
        eval_id: Experiment id from :func:`create_session`. Empty: the
            evaluations are not archived (useful for trying an algorithm out).
        address: ``host:port`` of the Evaluator.
        penalty_handler: Value for points outside the domain; defaults to
            :class:`ViolationPenalty`.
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
        address: str = "localhost:50051",
        penalty_handler: Optional[BoundsPenalty] = None,
        run_index: Optional[int] = None,
        seed: Optional[int] = None,
        wait_for_slot: bool = False,
    ):
        self.problem_id = problem_id
        self.eval_id = eval_id
        self.address = address
        self.penalty_handler = penalty_handler or ViolationPenalty()
        # Recorded in the run's manifest; run_index also fixes the run number.
        self.run_index = run_index
        self.seed = seed
        # At the server's session limit: wait for a slot instead of failing.
        self.wait_for_slot = wait_for_slot
        self.info: Optional[ProblemInfo] = None

        self._channel: Optional[grpc.Channel] = None
        self._stub: Optional[evaluator_pb2_grpc.EvaluatorStub] = None
        self._send_q: Optional[queue.Queue] = None
        self._results: Optional[Iterable[evaluator_pb2.EvalResult]] = None
        self._sentinel = object()

    # -- session lifecycle ---------------------------------------------------

    def __enter__(self) -> "EvalClient":
        """Open the session and read the task description into :attr:`info`.

        Raises:
            RuntimeError: The server refused the session (unknown problem, invalid
                id, or the session limit when ``wait_for_slot`` is false).
        """
        started = time.monotonic()
        notified = False
        while True:
            self._channel = grpc.insecure_channel(self.address)
            self._stub = evaluator_pb2_grpc.EvaluatorStub(self._channel)
            self._send_q = queue.Queue()
            metadata = [("problem-id", self.problem_id), ("eval-id", self.eval_id)]
            if self.run_index is not None:
                metadata.append(("run-index", str(int(self.run_index))))
            if self.seed is not None:
                metadata.append(("run-seed", str(int(self.seed))))
            self._results = self._stub.Evaluate(
                self._request_iter(), metadata=metadata,
            )
            # The server answers the open with the task description, or ends
            # the call with an error (bad id, unknown problem, session limit).
            md = dict(self._results.initial_metadata() or ())
            if "problem-dim" in md:
                self.info = _info_from_metadata(self.problem_id, md)
                return self

            code, details = self._results.code(), self._results.details()
            self._send_q.put(self._sentinel)
            self._channel.close()
            if code == grpc.StatusCode.RESOURCE_EXHAUSTED and self.wait_for_slot:
                notified = _slot_notice(self.problem_id,
                                        time.monotonic() - started, notified)
                time.sleep(_SLOT_RETRY)
                continue
            raise RuntimeError(f"Evaluate session refused: {code} {details}")

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Close the session; the run is archived as complete.

        Raises:
            RuntimeError: The server could not archive the run completely.
        """
        if self._send_q is not None:
            self._send_q.put(self._sentinel)  # half-close the request stream
        close_error = None
        if self._results is not None:
            try:
                for _ in self._results:  # drain any in-flight replies
                    pass
            except grpc.RpcError as e:
                close_error = e
        if self._channel is not None:
            self._channel.close()
        # The server ends the stream with an error when the run could not be
        # archived completely; surface it rather than let the caller believe
        # the run was stored. (Don't mask an exception already propagating.)
        if close_error is not None and exc_type is None:
            raise RuntimeError(
                f"Evaluate session ended with error: {close_error.code()} "
                f"{close_error.details()}") from close_error

    def _request_iter(self):
        assert self._send_q is not None
        while True:
            item = self._send_q.get()
            if item is self._sentinel:
                return
            yield item

    # -- one evaluation ------------------------------------------------------

    def evaluate(self, vector, gradient: bool = False):
        """Evaluate the objective at one point.

        Every call counts as one evaluation and is archived, including calls for
        points outside the domain.

        Args:
            vector: The point, as a list or NumPy array of length
                ``info.dimension``.
            gradient: Also return the gradient of the objective at the point.

        Returns:
            The objective value, or the penalty if the point lies outside the
            domain. With ``gradient=True`` a tuple ``(value, grad)``, where ``grad``
            is a list, or ``None`` if the task provides no gradient or the point
            is outside the domain.

        Raises:
            ValueError: The point has the wrong dimension.
            RuntimeError: The session was aborted (archiving failed, the server
                shut down or disappeared).
        """
        if hasattr(vector, "tolist"):
            vector = vector.tolist()
        req = evaluator_pb2.EvalVector(values=list(vector),
                                       want_gradient=bool(gradient))
        assert self._send_q is not None and self._results is not None
        self._send_q.put(req)
        try:
            result = next(self._results)
        except StopIteration as e:
            raise RuntimeError("server closed the Evaluate stream unexpectedly") from e
        except grpc.RpcError as e:
            raise RuntimeError(f"Evaluate RPC failed: {e.code()} {e.details()}") from e

        status = result.status
        if status & DIMENSION_MISMATCH:
            raise ValueError("Dimension mismatch")
        if status & UNSUPPORTED_PLUGIN_ID:
            raise ValueError(f"Unsupported problem id: {self.problem_id}")
        if status & PLUGIN_RUNTIME_ERROR:
            raise RuntimeError("Plugin runtime error")
        if status & OUT_OF_BOUND_VIOLATION:
            # On an OOB result the server fills `violation` with the
            # per-coordinate distance outside the box. No gradient outside the
            # feasible region.
            value = self.penalty_handler(vector, list(result.violation))
            return (value, None) if gradient else value
        if gradient:
            grad = list(result.gradient) if result.gradient else None
            return result.value, grad
        return result.value

    def __call__(self, vector, gradient: bool = False):
        """Same as :meth:`evaluate`, so the session can be passed as an objective."""
        return self.evaluate(vector, gradient=gradient)


def _info_from_metadata(problem_id: str, md: dict) -> ProblemInfo:
    def text(key):
        raw = md.get(key, b"")
        return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw

    return ProblemInfo(
        problem_id=problem_id,
        plugin=text("problem-plugin"),
        name=text("problem-name-bin") or problem_id,
        description=text("problem-description-bin"),
        dimension=int(md["problem-dim"]),
        lower=float(md["problem-lower"]),
        upper=float(md["problem-upper"]),
        optimum=float(md["problem-optimum"]) if "problem-optimum" in md else None,
        has_gradient=md.get("problem-has-gradient") == "1",
    )


# -- session id + transport -------------------------------------------------

def create_session(
    prefix: str = "eval",
    archivist_address: str = "localhost:50052",
) -> str:
    """Create a new experiment and return its id.

    The Archivist builds the id from ``prefix``, the date, the time and a
    counter, e.g. ``"cmaes-20261117-100002-3"``. :func:`run_suite` calls this
    for you.

    Args:
        prefix: Start of the id, usually the algorithm name. Letters, digits,
            ``.``, ``_`` and ``-`` only.
        archivist_address: ``host:port`` of the Archivist.

    Returns:
        The experiment id (``eval_id``).
    """
    with grpc.insecure_channel(archivist_address) as ch:
        stub = archivist_pb2_grpc.ArchivistStub(ch)
        resp = stub.CreateSession(
            archivist_pb2.CreateSessionRequest(prefix=prefix))
        return resp.eval_id


def list_sessions(
    archivist_address: str = "localhost:50052",
) -> List[tuple]:
    """List the experiments stored by the Archivist.

    Args:
        archivist_address: ``host:port`` of the Archivist.

    Returns:
        ``[(eval_id, [problem_id, ...]), ...]`` sorted by id, i.e. by creation
        time.
    """
    with grpc.insecure_channel(archivist_address) as ch:
        stub = archivist_pb2_grpc.ArchivistStub(ch)
        resp = stub.ListSessions(archivist_pb2.ListSessionsRequest())
        return [(s.eval_id, list(s.problems)) for s in resp.sessions]


def compare_sessions(
    eval_id_a: str,
    eval_id_b: str,
    archivist_address: str = "localhost:50052",
) -> dict:
    """Compare two experiments with the Mann-Whitney U test, task by task.

    The sample of each experiment is the best value reached in each of its
    complete runs (lower is better); the test is two-sided. To write the
    comparison to a file use ``export_results`` with ``"mann-whitney"``.

    Args:
        eval_id_a: Id of experiment A.
        eval_id_b: Id of experiment B.
        archivist_address: ``host:port`` of the Archivist.

    Returns:
        ``{problem_id: result}`` for the tasks present in both experiments. Each
        result has ``runs_a``, ``runs_b``, ``median_a``, ``median_b``, ``u``
        (number of run pairs in which A ended better, ties count 1/2),
        ``p_value`` and ``exact`` (exact distribution or normal approximation).
    """
    with grpc.insecure_channel(archivist_address) as ch:
        stub = archivist_pb2_grpc.ArchivistStub(ch)
        resp = stub.CompareSessions(archivist_pb2.CompareRequest(
            eval_id_a=eval_id_a, eval_id_b=eval_id_b))
        return {name: resp.problems[name] for name in sorted(resp.problems)}


def detect_transport(shm_id: str = "opteval_evaluator") -> str:
    """Return ``"shm"`` if a shared-memory server is running, else ``"grpc"``.

    Checks whether the server's connect region ``/dev/shm/<shm_id>_connect``
    exists.

    Args:
        shm_id: The server's ``evaluator.shm_id`` setting.
    """
    return "shm" if os.path.exists(f"/dev/shm/{shm_id}_connect") else "grpc"


class Problem:
    """A task to run an algorithm on, with the number of independent runs.

    Args:
        problem_id: Id of the task in the server's problem catalog, e.g.
            ``"f8"``; see :func:`load_catalog`.
        runs: Number of independent runs. Each run is its own session, gets
            its own seed and is stored as its own file.

    Raises:
        ValueError: ``runs`` is smaller than 1.
    """

    def __init__(self, problem_id: str, runs: int = 1):
        if runs < 1:
            raise ValueError(f"runs must be >= 1 (got {runs} for {problem_id!r})")
        self.problem_id = problem_id
        self.runs = runs

    def __repr__(self) -> str:
        return f"Problem({self.problem_id!r}, runs={self.runs})"


def load_catalog(path: str) -> dict:
    """Read a problem catalog (``problems.json`` in the server's plugins dir).

    Useful to pick the tasks of an experiment without listing them by hand::

        catalog = oe.load_catalog("OptEval-Server/plugins/problems.json")
        problems = [oe.Problem(pid, runs=15)
                    for pid, entry in catalog.items() if entry["dimension"] == 10]

    Args:
        path: Path of the catalog file.

    Returns:
        ``{problem_id: entry}``, where each entry is a dict with ``plugin``,
        ``dimension``, ``bounds`` (``[lower, upper]``) and, if given,
        ``optimum``, ``name`` and ``description``.
    """
    import json
    with open(path) as f:
        return dict(json.load(f)["problems"])


# -- parallel runner ----------------------------------------------------------

def _seed_rngs(seed: int) -> None:
    """Seed this worker's RNGs so the run is reproducible yet distinct.

    Seeds both Python's ``random`` and ``numpy.random`` global state, which is
    what off-the-shelf optimizers (e.g. CMA-ES) draw from — so the optimizer
    stays untouched while each run gets its own deterministic stream.
    """
    import random as _random
    _random.seed(seed)
    try:
        import numpy as _np
    except ImportError:
        return
    _np.random.seed(seed & 0xFFFFFFFF)  # numpy seeds are 32-bit


def _run_single_experiment(
    problem_id, optimizer_func, eval_id, transport, address, shm_id,
    penalty_handler, seed, run_index, args, kwargs,
):
    if seed is not None:
        _seed_rngs(seed)
    # A suite may start more runs than the server has session slots; the
    # surplus waits for a slot instead of failing.
    common = dict(problem_id=problem_id, eval_id=eval_id,
                  penalty_handler=penalty_handler, run_index=run_index,
                  seed=seed, wait_for_slot=True)
    if transport == "shm":
        # Lazy import so workers don't pull in ShmEvalClient when not needed
        # (and so an installed-but-broken SHM client can't break the gRPC path).
        from ._shm_client import ShmEvalClient
        client_ctx = ShmEvalClient(shm_id=shm_id, **common)
    elif transport == "grpc":
        client_ctx = EvalClient(address=address, **common)
    else:
        raise ValueError(
            f"unknown transport {transport!r}; expected 'grpc' or 'shm'")

    with client_ctx as client:
        return optimizer_func(client, *args, **kwargs)


def _run_single_wrapper(payload):
    return _run_single_experiment(*payload)


def run_suite(
    problems: Sequence,
    optimizer_func: Callable,
    *args,
    prefix: str = "eval",
    address: str = "localhost:50051",
    shm_id: str = "opteval_evaluator",
    archivist_address: str = "localhost:50052",
    penalty_handler: Optional[BoundsPenalty] = None,
    base_seed: Optional[int] = 0,
    max_parallel: Optional[int] = None,
    **kwargs,
) -> str:
    """Run an algorithm on a list of tasks and return the experiment id.

    Creates an experiment, then runs ``optimizer_func(client, *args,
    **kwargs)`` once per run, each in its own process with its own session
    ``client`` (:class:`EvalClient` or :class:`ShmEvalClient`, detected
    automatically). Every evaluation is archived; the results can then be
    exported with :func:`export_results` or viewed in OptViz.

    Run *i* of the suite (counting over the problems in order, then over
    their runs) has its random generators seeded with ``base_seed + i``
    before the algorithm starts, so repeating the call reproduces every run.
    The seed is stored in the run's manifest and the *k*-th run of a task is
    stored as ``run_<k>``. Algorithms with their own generator should draw
    its seed from ``numpy.random``.

    Example::

        def random_search(client, budget):
            info = client.info
            for _ in range(budget):
                client.evaluate([random.uniform(info.lower, info.upper)
                                 for _ in range(info.dimension)])

        if __name__ == "__main__":
            eval_id = oe.run_suite([oe.Problem("f8", runs=15)],
                                   random_search, 10_000, prefix="random")

    Args:
        problems: :class:`Problem` objects, or problem ids (one run each).
        optimizer_func: The algorithm: a module-level function taking the
            session as its first argument.
        *args: Further positional arguments for ``optimizer_func``.
        prefix: Start of the experiment id, usually the algorithm name.
        address: ``host:port`` of a gRPC Evaluator.
        shm_id: ``shm_id`` of a shared-memory Evaluator.
        archivist_address: ``host:port`` of the Archivist.
        penalty_handler: Value for points outside the domain; defaults to
            :class:`ViolationPenalty`.
        base_seed: Seed of the first run; ``None`` leaves the generators
            unseeded (not reproducible).
        max_parallel: Largest number of runs at a time; defaults to the CPU
            count. With shared memory, half the CPU count is usually fastest.
        **kwargs: Further keyword arguments for ``optimizer_func``.

    Returns:
        The experiment id (``eval_id``).
    """
    if penalty_handler is None:
        penalty_handler = ViolationPenalty()

    # Normalise to Problem objects (a bare "f1.so" means one run).
    norm = [p if isinstance(p, Problem) else Problem(p) for p in problems]

    eval_id = create_session(prefix=prefix, archivist_address=archivist_address)
    transport = detect_transport(shm_id)
    print(f"[run_suite] eval_id={eval_id} transport={transport}")

    # One task per independent run. Each run gets its own seed (base_seed + its
    # position in the suite) and its number among the runs of its problem.
    payloads = []
    runs_of = {}
    for prob in norm:
        for _ in range(prob.runs):
            idx = len(payloads)
            run_index = runs_of.get(prob.problem_id, 0)
            runs_of[prob.problem_id] = run_index + 1
            payloads.append((
                prob.problem_id, optimizer_func, eval_id, transport, address,
                shm_id, penalty_handler,
                None if base_seed is None else base_seed + idx,
                run_index, args, kwargs,
            ))
    nproc = min(len(payloads), os.cpu_count() or 4)
    if max_parallel is not None:
        nproc = max(1, min(nproc, int(max_parallel)))
    with multiprocessing.Pool(processes=nproc) as pool:
        pool.map(_run_single_wrapper, payloads)
    return eval_id


# -- plotting ---------------------------------------------------------------

class ConvergencePlot:
    """Settings of the convergence plot, for :func:`export_results`.

    Use it instead of the string ``"convergence"`` to change the defaults.

    Args:
        windows: Number of points of the curve; ``None`` uses the server
            default (200).
        log_scale: Logarithmic value axis.
        label: Panel title instead of the problem id.
    """

    def __init__(self, windows: Optional[int] = None, log_scale: bool = True,
                 label: Optional[str] = None):
        self.windows = windows
        self.log_scale = log_scale
        self.label = label


class ECDFPlot:
    """Settings of the ECDF of evaluated values, for :func:`export_results`.

    Use it instead of the string ``"ecdf"`` to change the defaults.

    Args:
        percentiles: Levels in [0, 1] at which the distribution is sampled;
            ``None`` uses the server default (13 levels, dense at both ends).
        value_min: Lower end of the value axis (used with ``value_max``).
        value_max: Upper end of the value axis.
        log_scale: Logarithmic value axis.
        label: Panel title instead of the problem id.
    """

    def __init__(self, percentiles: Optional[Sequence[float]] = None,
                 value_min: Optional[float] = None,
                 value_max: Optional[float] = None,
                 log_scale: bool = True, label: Optional[str] = None):
        self.percentiles = percentiles
        self.value_min = value_min
        self.value_max = value_max
        self.log_scale = log_scale
        self.label = label


def _normalise_plots(plots):
    """plots dict -> {problem_id: (ConvergencePlot|None, ECDFPlot|None)}.

    Accepts ``{problem_id: [ConvergencePlot(...), ECDFPlot(...)]}`` or a single
    plot object per problem. Order of problems is preserved.
    """
    out = {}
    for problem_id, spec in plots.items():
        items = spec if isinstance(spec, (list, tuple)) else [spec]
        conv = next((p for p in items if isinstance(p, ConvergencePlot)), None)
        ecdf = next((p for p in items if isinstance(p, ECDFPlot)), None)
        out[problem_id] = (conv, ecdf)
    return out


def _to_plot_specs(norm):
    """{problem_id: (conv, ecdf)} -> list[PlotSpec] carrying every knob."""
    specs = []
    for problem_id, (conv, ecdf) in norm.items():
        spec = archivist_pb2.PlotSpec(
            problem_id=problem_id,
            include_convergence=conv is not None,
            include_ecdf=ecdf is not None,
        )
        if conv is not None:
            if conv.windows:
                spec.convergence_windows = int(conv.windows)
            spec.convergence_log_scale = bool(conv.log_scale)
            if conv.label:
                spec.convergence_label = conv.label
        if ecdf is not None:
            if ecdf.percentiles:
                spec.ecdf_percentiles.extend(float(p) for p in ecdf.percentiles)
            spec.ecdf_log_scale = bool(ecdf.log_scale)
            if ecdf.label:
                spec.ecdf_label = ecdf.label
            if ecdf.value_min is not None and ecdf.value_max is not None:
                spec.ecdf_value_range = True
                spec.ecdf_value_min = float(ecdf.value_min)
                spec.ecdf_value_max = float(ecdf.value_max)
        specs.append(spec)
    return specs


def fetch_plot_data(
    eval_id: str,
    plots=None,
    archivist_address: str = "localhost:50052",
) -> archivist_pb2.PlotData:
    """Get the aggregated results of one experiment from the Archivist.

    These are the numbers behind the plots of :func:`export_results` and
    OptViz, for your own analysis.

    Args:
        eval_id: Experiment id.
        plots: ``None`` for all tasks with default settings, or
            ``{problem_id: [ConvergencePlot(...), ECDFPlot(...)]}`` to select
            tasks and change the settings.
        archivist_address: ``host:port`` of the Archivist.

    Returns:
        A ``PlotData`` message: ``problems`` maps each problem id to a result
        with ``convergence`` (points ``x``, ``mean``), ``ecdf`` (``percentile``,
        ``value``), ``runtime_ecdf`` (``evaluations``, ``fraction``),
        ``targets`` (``precision``, ``runs_reached``, ``ert``), ``runs_used``,
        ``runs_skipped``, ``name``, ``has_optimum`` and ``optimum``.
    """
    specs = [] if plots is None else _to_plot_specs(_normalise_plots(plots))
    with grpc.insecure_channel(archivist_address) as ch:
        stub = archivist_pb2_grpc.ArchivistStub(ch)
        req = archivist_pb2.PlotRequest(eval_id=eval_id, problems=specs)
        return stub.GetPlotData(req)


# -- report export ----------------------------------------------------------

def _report_entry(sessions, items):
    """One report entry -> (eval-ids, ConvergencePlot|None, ECDFPlot|None,
    runtime ECDF wanted, test wanted)."""
    ids = (sessions,) if isinstance(sessions, str) else tuple(sessions)
    if not ids:
        raise ValueError("a report entry needs at least one eval-id")
    if items is None:
        items = ["convergence", "ecdf", "runtime-ecdf"]
        if len(ids) > 1:
            items.append("mann-whitney")
    elif isinstance(items, (str, ConvergencePlot, ECDFPlot)):
        items = [items]
    conv = ecdf = None
    runtime = test = False
    for item in items:
        if isinstance(item, ConvergencePlot) or item == "convergence":
            conv = item if isinstance(item, ConvergencePlot) else ConvergencePlot()
        elif isinstance(item, ECDFPlot) or item == "ecdf":
            ecdf = item if isinstance(item, ECDFPlot) else ECDFPlot()
        elif item == "runtime-ecdf":
            runtime = True
        elif item == "mann-whitney":
            test = True
        else:
            raise ValueError(
                f"unknown report item {item!r}; use 'convergence', 'ecdf', "
                "'runtime-ecdf', 'mann-whitney', ConvergencePlot(...) or "
                "ECDFPlot(...)")
    if test and len(ids) < 2:
        raise ValueError("'mann-whitney' compares sessions: give it a tuple "
                         "of at least two eval-ids")
    return ids, conv, ecdf, runtime, test


def _session_plots(eval_id, conv, ecdf, archivist_address):
    """{problem_id: ProblemPlot} for one session, honouring the plot knobs."""
    data = fetch_plot_data(eval_id, archivist_address=archivist_address)
    custom = (conv is not None and conv.windows) or \
             (ecdf is not None and ecdf.percentiles)
    if custom and data.problems:
        data = fetch_plot_data(
            eval_id,
            {name: [p for p in (conv or ConvergencePlot(), ecdf or ECDFPlot())]
             for name in data.problems},
            archivist_address)
    return dict(data.problems)


def _problem_title(problem, plots):
    """'f3 (Rastrigin)' when any session recorded the problem's name."""
    name = next((pp.name for pp in plots if pp.name), "")
    return f"{problem} ({name})" if name and name != problem else problem


# Errors below this are drawn at it, so a run that hit the optimum exactly
# stays on a log-scaled plot (the smallest target is 1e-8).
_ERROR_FLOOR = 1e-12


def _export_figure(ids, data, conv, ecdf, runtime, path):
    """One row per problem, one column per requested panel, sessions overlaid."""
    try:
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
    except ImportError as e:
        raise ImportError("export_results needs matplotlib for plots: "
                          "pip install 'opteval[plot]'") from e

    problems = sorted({name for plots in data.values() for name in plots})
    panels = [kind for kind, wanted in (("convergence", conv), ("ecdf", ecdf),
                                        ("runtime", runtime)) if wanted]
    legend_h = 0.3 * len(ids) + 0.2
    height = 3.6 * len(problems) + legend_h
    fig = Figure(figsize=(6.0 * len(panels), height))
    axes = fig.subplots(len(problems), len(panels), squeeze=False)

    for row, problem in enumerate(problems):
        present = [(i, eid) for i, eid in enumerate(ids) if problem in data[eid]]
        title = _problem_title(problem, [data[eid][problem] for _, eid in present])
        runs = " / ".join(str(data[eid][problem].runs_used) for _, eid in present)
        skipped = [data[eid][problem].runs_skipped for _, eid in present]
        note = f"runs: {runs}"
        if any(skipped):
            note += f", incomplete skipped: {' / '.join(map(str, skipped))}"
        for col, kind in enumerate(panels):
            ax = axes[row, col]
            ax.grid(True, alpha=0.4)
            if kind == "convergence":
                # With a known optimum plot the error, which stays positive and
                # spans orders of magnitude; otherwise the value itself.
                optimum = next((data[eid][problem].optimum for _, eid in present
                                if data[eid][problem].has_optimum), None)
                ys_all = []
                for i, eid in present:
                    pts = data[eid][problem].convergence
                    ys = [p.mean - optimum if optimum is not None else p.mean
                          for p in pts]
                    if optimum is not None:
                        ys = [max(y, _ERROR_FLOOR) for y in ys]
                    ys_all += ys
                    ax.plot([p.x for p in pts], ys, color=f"C{i}")
                ax.set_title(f"{conv.label or title}: convergence ({note})", fontsize=10)
                ax.set_xlabel("evaluations")
                ax.set_ylabel("best value so far - optimum, mean over runs"
                              if optimum is not None
                              else "best value so far, mean over runs")
                if conv.log_scale and ys_all and min(ys_all) > 0:
                    ax.set_yscale("log")
            elif kind == "ecdf":
                for i, eid in present:
                    pts = data[eid][problem].ecdf
                    ax.plot([p.value for p in pts], [p.percentile for p in pts],
                            drawstyle="steps-post", color=f"C{i}")
                ax.set_title(f"{ecdf.label or title}: ECDF of evaluated values",
                             fontsize=10)
                ax.set_xlabel("value")
                ax.set_ylabel("share of evaluations")
                ax.set_ylim(0.0, 1.05)
                if ecdf.log_scale:
                    ax.set_xscale("log")
                if ecdf.value_min is not None and ecdf.value_max is not None:
                    ax.set_xlim(*sorted((ecdf.value_min, ecdf.value_max)))
            else:
                drawn = False
                for i, eid in present:
                    pts = data[eid][problem].runtime_ecdf
                    if not pts:
                        continue
                    drawn = True
                    # Start every curve at zero so the first step is visible.
                    ax.plot([pts[0].evaluations] + [p.evaluations for p in pts],
                            [0.0] + [p.fraction for p in pts],
                            drawstyle="steps-post", color=f"C{i}")
                ax.set_title(f"{title}: runtime ECDF, targets optimum + "
                             "1e2 ... 1e-8", fontsize=10)
                ax.set_xlabel("evaluations")
                ax.set_ylabel("share of (run, target) pairs reached")
                ax.set_ylim(0.0, 1.05)
                if drawn:
                    ax.set_xscale("log")
                else:
                    ax.text(0.5, 0.5, "the problem declares no optimum",
                            ha="center", va="center", transform=ax.transAxes)

    fig.legend(handles=[Line2D([], [], color=f"C{i}", label=eid)
                        for i, eid in enumerate(ids)],
               loc="upper center", ncol=1, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - legend_h / height))
    fig.savefig(path, dpi=150)


def _export_targets(ids, data, path):
    """Fixed-target table: runs that reached each target and the ERT."""
    letters = [chr(ord("A") + i) if i < 26 else f"S{i}" for i in range(len(ids))]
    lines = [
        "Fixed-target results. A target is the problem's optimum + precision.",
        "reached = runs that reached the target; ERT = expected running time:",
        "evaluations spent by all runs (to the target, or to their end if they",
        "missed it) divided by the number of runs that reached it.",
        "",
    ]
    lines += [f"{letter} = {eid}" for letter, eid in zip(letters, ids)]
    for problem in sorted({name for plots in data.values() for name in plots}):
        present = [(letter, data[eid][problem]) for letter, eid in zip(letters, ids)
                   if problem in data[eid]]
        title = _problem_title(problem, [pp for _, pp in present])
        lines.append("")
        if not any(pp.targets for _, pp in present):
            lines.append(f"{title}: the problem declares no optimum")
            continue
        lines.append(f"{title}, optimum {present[0][1].optimum:g}")
        lines.append(f"{'precision':<11}" + "".join(
            f"{letter + ' reached':>12}{letter + ' ERT':>12}" for letter, _ in present))
        for k in range(len(next(pp.targets for _, pp in present if pp.targets))):
            row = ""
            for _, pp in present:
                if not pp.targets:
                    row += f"{'-':>12}{'-':>12}"
                    continue
                t = pp.targets[k]
                ert = f"{t.ert:.1f}" if t.runs_reached else "-"
                row += f"{f'{t.runs_reached}/{pp.runs_used}':>12}{ert:>12}"
                precision = t.precision
            lines.append(f"{precision:<11.0e}" + row)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _export_tests(ids, alpha, path, archivist_address, problems=None):
    """Pairwise Mann-Whitney U tests between the sessions, as a text table."""
    results = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            res = compare_sessions(a, b, archivist_address)
            if problems is not None:
                res = {name: c for name, c in res.items() if name in problems}
            results.append((a, b, res))
    n_tests = sum(len(res) for _, _, res in results)
    level = alpha / max(1, n_tests)

    lines = [
        "Mann-Whitney U test, two-sided, on the best value reached in each "
        "complete run (lower is better).",
        f"Significance level {alpha:g}, Bonferroni-corrected for {n_tests} "
        f"test(s): {level:.4g}",
    ]
    for a, b, res in results:
        lines += [
            "", f"A = {a}", f"B = {b}",
            f"{'problem':<16}{'runs A':>7}{'runs B':>7}{'median A':>13}"
            f"{'median B':>13}{'P(A<B)':>8}{'p-value':>10}  result",
        ]
        for name, c in res.items():
            pairs = c.runs_a * c.runs_b
            if c.p_value < level:
                verdict = "A better" if c.u > pairs / 2 else "B better"
            else:
                verdict = "no significant difference"
            lines.append(
                f"{name:<16}{c.runs_a:>7}{c.runs_b:>7}{c.median_a:>13.4g}"
                f"{c.median_b:>13.4g}{c.u / pairs:>8.2f}{c.p_value:>10.3g}"
                f"  {verdict}")
        if not res:
            lines.append("(no problem with complete runs in both sessions)")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def export_results(
    report,
    output_dir: str = "report",
    alpha: float = 0.05,
    archivist_address: str = "localhost:50052",
    problems: Optional[Sequence[str]] = None,
) -> List[str]:
    """Write plots and statistical comparisons of stored experiments to files.

    ``report`` maps what to export to the items to produce. A key is one
    experiment id, or a tuple of ids to overlay on shared plots and compare::

        oe.export_results({
            eid_a: ["convergence"],
            eid_b: ["ecdf"],
            (eid_a, eid_b): ["convergence", "runtime-ecdf", "mann-whitney"],
        }, output_dir="report")

    Items:

    * ``"convergence"``: mean best-so-far value against evaluations, as the
      error to the optimum when the catalog gives one. A
      :class:`ConvergencePlot` changes the settings.
    * ``"ecdf"``: distribution of all evaluated values. An :class:`ECDFPlot`
      changes the settings.
    * ``"runtime-ecdf"``: share of (run, target) pairs reached against
      evaluations, for the targets optimum + 1e2 ... 1e-8, plus a table with
      the expected running time (ERT). Needs the problem's optimum in the
      catalog.
    * ``"mann-whitney"``: two-sided Mann-Whitney U test on the best value of
      each run, for every pair of experiments in the key; needs two or more
      experiments.

    Shortcuts: ``export_results(eid)`` exports every plot of one experiment,
    ``export_results([eid_a, eid_b])`` every overlaid plot plus the test.

    Each entry writes ``<name>.png`` with one row per task and, if requested,
    ``<name>_targets.txt`` and ``<name>_mann-whitney.txt``; ``<name>`` is the
    id, or the ids joined with ``_vs_``.

    Args:
        report: What to export, as described above.
        output_dir: Directory for the files; created if missing.
        alpha: Significance level of the test before the Bonferroni correction
            for the number of tests in one file.
        archivist_address: ``host:port`` of the Archivist.
        problems: Only these problem ids; default all.

    Returns:
        Paths of the written files.

    Raises:
        ValueError: Unknown item, a test for a single experiment, or no stored
            results for the requested experiments and tasks.
        ImportError: matplotlib is not installed (``pip install 'opteval[plot]'``).
    """
    if isinstance(report, str):
        report = {report: None}
    elif not isinstance(report, dict):
        report = {tuple(report): None}

    entries = [_report_entry(k, v) for k, v in report.items()]
    os.makedirs(output_dir, exist_ok=True)
    written = []
    for ids, conv, ecdf, runtime, test in entries:
        name = "_vs_".join(ids)
        if conv is not None or ecdf is not None or runtime:
            data = {eid: _session_plots(eid, conv, ecdf, archivist_address)
                    for eid in ids}
            if problems is not None:
                data = {eid: {name: pp for name, pp in plots.items()
                              if name in problems}
                        for eid, plots in data.items()}
            if not any(data.values()):
                raise ValueError(f"no stored results for {', '.join(ids)}")
            path = os.path.join(output_dir, f"{name}.png")
            _export_figure(ids, data, conv, ecdf, runtime, path)
            written.append(path)
            if runtime:
                path = os.path.join(output_dir, f"{name}_targets.txt")
                _export_targets(ids, data, path)
                written.append(path)
        if test:
            path = os.path.join(output_dir, f"{name}_mann-whitney.txt")
            _export_tests(ids, alpha, path, archivist_address, problems)
            written.append(path)
    for path in written:
        print(f"Saved {path}")
    return written
