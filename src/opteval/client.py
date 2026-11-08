"""Python client for the gRPC-based OptEval server.

The server is split into two services:
    * Evaluator  (default port 50051) — bidi-stream Evaluate RPC,
      or POSIX shared memory under /dev/shm. The transport is auto-detected.
    * Archivist  (default port 50052) — CreateSession / GetPlotData unary RPCs.
      Always gRPC; it owns eval-id generation and the plot data.

This module gives a thread/process-friendly API that mirrors the original
ZMQ client's shape (context manager + ``evaluate(vector) -> float``), and a
``plot_results`` helper that renders convergence + ECDF using matplotlib.
"""

from __future__ import annotations

import multiprocessing
import os
import queue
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


class BoundsPenalty:
    """Base class for handling out-of-bounds penalties.

    Called with the offending vector and ``violation`` — a list of the
    per-coordinate boundary-violation distances the server reports for that
    point (how far each coordinate lies outside the box; 0 where in-bounds).
    The list is empty when the plugin does not expose its bounds.
    """
    def __call__(self, vector, violation) -> float:
        raise NotImplementedError


class FlatPenalty(BoundsPenalty):
    """Constant penalty. Simple, but a flat value makes gradient-free methods
    like CMA-ES see "flat fitness" and stop early; prefer :class:`ViolationPenalty`.
    """
    def __init__(self, penalty_value: float = 1e10):
        self.penalty_value = penalty_value

    def __call__(self, vector, violation) -> float:
        return float(self.penalty_value)


class QuadraticPenalty(BoundsPenalty):
    """Client-side penalty: ``penalty_factor * sum((x - center) ** 2)``.

    Graded by distance from ``center_offset`` rather than by the actual boundary
    violation, so it needs no bound information from the server.
    """
    def __init__(
        self,
        penalty_factor: float = 1e6,
        center_offset: float = 0.0,
    ):
        self.penalty_factor = penalty_factor
        self.center_offset = center_offset

    def __call__(self, vector, violation) -> float:
        distance_sq = sum((x - self.center_offset) ** 2 for x in vector)
        return float(self.penalty_factor * distance_sq)


class ViolationPenalty(BoundsPenalty):
    """Bound-aware graded penalty: ``base + factor * sum(violation ** 2)``.

    Uses the server-reported per-coordinate violation vector, so the penalty
    grows the further a point lies outside the feasible box — giving the
    optimizer a gradient back toward feasibility (no flat-fitness early stop).
    ``base`` keeps every infeasible point worse than any feasible one. Falls
    back to ``base`` when the violation is unavailable (plugin exposes no
    bounds, i.e. an empty vector).
    """
    def __init__(self, base: float = 1e6, factor: float = 1e6):
        self.base = base
        self.factor = factor

    def __call__(self, vector, violation) -> float:
        if not violation:  # empty: bounds unknown -> flat fallback
            return float(self.base)
        magnitude = sum(d * d for d in violation)
        return float(self.base + self.factor * magnitude)


class EvalClient:
    """One Evaluator.Evaluate bidi-stream session.

    Wire identity (eval-id, plugin-id) is fixed at construction time and
    sent as gRPC initial metadata. Each ``evaluate(vector)`` writes one
    request frame and blocks for one response. Closing the context manager
    half-closes the stream so the server can finalize the session.

    The Evaluator's ``max_concurrent_sessions`` setting caps the number of
    simultaneous EvalClient instances the server will accept.
    """

    def __init__(
        self,
        plugin_id: str,
        eval_id: str = "",
        address: str = "localhost:50051",
        penalty_handler: Optional[BoundsPenalty] = None,
    ):
        self.plugin_id = plugin_id
        self.eval_id = eval_id
        self.address = address
        self.penalty_handler = penalty_handler or ViolationPenalty()

        self._channel: Optional[grpc.Channel] = None
        self._stub: Optional[evaluator_pb2_grpc.EvaluatorStub] = None
        self._send_q: Optional[queue.Queue] = None
        self._results: Optional[Iterable[evaluator_pb2.EvalResult]] = None
        self._sentinel = object()

    # -- session lifecycle ---------------------------------------------------

    def __enter__(self) -> "EvalClient":
        self._channel = grpc.insecure_channel(self.address)
        self._stub = evaluator_pb2_grpc.EvaluatorStub(self._channel)
        self._send_q = queue.Queue()
        metadata = (("plugin-id", self.plugin_id), ("eval-id", self.eval_id))
        self._results = self._stub.Evaluate(
            self._request_iter(), metadata=metadata,
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._send_q is not None:
            self._send_q.put(self._sentinel)  # half-close the request stream
        if self._results is not None:
            try:
                for _ in self._results:  # drain any in-flight replies
                    pass
            except grpc.RpcError:
                pass
        if self._channel is not None:
            self._channel.close()

    def _request_iter(self):
        assert self._send_q is not None
        while True:
            item = self._send_q.get()
            if item is self._sentinel:
                return
            yield item

    # -- one evaluation ------------------------------------------------------

    def evaluate(self, vector, gradient: bool = False):
        """Evaluate one point.

        With ``gradient=False`` (default) returns the objective value (or the
        penalty for an out-of-bounds point). With ``gradient=True`` returns a
        ``(value, grad)`` tuple, where ``grad`` is the objective gradient as a
        list, or ``None`` when it is unavailable (plugin exposes no gradient,
        or the point was out of bounds).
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
            raise ValueError(f"Unsupported plugin id: {self.plugin_id}")
        if status & PLUGIN_RUNTIME_ERROR:
            raise RuntimeError("Plugin runtime error")
        if status & OUT_OF_BOUND_VIOLATION:
            # On an OOB result the server fills `violation` with the
            # per-coordinate distance outside the box (empty if the plugin
            # exposes no bounds). No gradient outside the feasible region.
            value = self.penalty_handler(vector, list(result.violation))
            return (value, None) if gradient else value
        if gradient:
            grad = list(result.gradient) if result.gradient else None
            return result.value, grad
        return result.value

    def __call__(self, vector, gradient: bool = False):
        return self.evaluate(vector, gradient=gradient)


# -- session id + transport -------------------------------------------------

def create_session(
    prefix: str = "eval",
    archivist_address: str = "localhost:50052",
) -> str:
    """Ask the Archivist to mint a fresh, unique eval-id and return it."""
    with grpc.insecure_channel(archivist_address) as ch:
        stub = archivist_pb2_grpc.ArchivistStub(ch)
        resp = stub.CreateSession(
            archivist_pb2.CreateSessionRequest(prefix=prefix))
        return resp.eval_id


def list_sessions(
    archivist_address: str = "localhost:50052",
) -> List[tuple]:
    """Return stored sessions as ``[(eval_id, [plugin_id, ...]), ...]``.

    Sorted by eval-id (chronological, since ids embed a timestamp).
    """
    with grpc.insecure_channel(archivist_address) as ch:
        stub = archivist_pb2_grpc.ArchivistStub(ch)
        resp = stub.ListSessions(archivist_pb2.ListSessionsRequest())
        return [(s.eval_id, list(s.plugins)) for s in resp.sessions]


def detect_transport(shm_id: str = "opteval_evaluator") -> str:
    """Pick the Evaluator transport by probing the environment.

    If the SHM connect region (``/dev/shm/<shm_id>_connect``) exists, the
    server is running in shared-memory mode; otherwise fall back to gRPC.
    """
    return "shm" if os.path.exists(f"/dev/shm/{shm_id}_connect") else "grpc"


class Problem:
    """One plugin to benchmark, with the number of independent runs to make.

    The N runs of a plugin are each their own Evaluator session; the Archivist
    numbers them and stores one ``run_<k>.dat`` per run. Plotting then averages
    convergence across runs and pools their values for the ECDF.
    """

    def __init__(self, plugin_id: str, runs: int = 1):
        if runs < 1:
            raise ValueError(f"runs must be >= 1 (got {runs} for {plugin_id!r})")
        self.plugin_id = plugin_id
        self.runs = runs

    def __repr__(self) -> str:
        return f"Problem(plugin_id={self.plugin_id!r}, runs={self.runs})"


# -- multi-plugin parallel runner -------------------------------------------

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
    plugin_id, optimizer_func, eval_id, transport, address, shm_id,
    penalty_handler, seed, args, kwargs,
):
    if seed is not None:
        _seed_rngs(seed)
    if transport == "shm":
        # Lazy import so workers don't pull in ShmEvalClient when not needed
        # (and so an installed-but-broken SHM client can't break the gRPC path).
        from ._shm_client import ShmEvalClient
        client_ctx = ShmEvalClient(
            plugin_id=plugin_id,
            eval_id=eval_id,
            shm_id=shm_id,
            penalty_handler=penalty_handler,
        )
    elif transport == "grpc":
        client_ctx = EvalClient(
            plugin_id=plugin_id,
            eval_id=eval_id,
            address=address,
            penalty_handler=penalty_handler,
        )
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
    **kwargs,
) -> str:
    """Run ``optimizer_func`` against each problem's plugin, in parallel.

    `problems` is a list of :class:`Problem` (or bare plugin-id strings, taken
    as one run each). Each problem's ``runs`` independent sessions are launched;
    every session opens its own Evaluator stream → its own server-side handler.

    The Archivist mints the eval-id (so independent invocations never collide);
    this function returns it. The Evaluator transport is auto-detected: SHM if
    its connect region exists, else gRPC.

    `base_seed` makes every run reproducible yet distinct: run *i* (counting
    over problems in order, then runs within each) seeds its worker RNGs with
    ``base_seed + i``. Re-running the same suite reproduces every run. Pass
    ``base_seed=None`` to leave the RNGs unseeded (nondeterministic).

    Returns the eval-id string; pass it to :func:`plot_results`.
    """
    if penalty_handler is None:
        penalty_handler = ViolationPenalty()

    # Normalise to Problem objects (a bare "f1.so" means one run).
    norm = [p if isinstance(p, Problem) else Problem(p) for p in problems]

    eval_id = create_session(prefix=prefix, archivist_address=archivist_address)
    transport = detect_transport(shm_id)
    print(f"[run_suite] eval_id={eval_id} transport={transport}")

    # One task per independent run; the Archivist assigns each run's index.
    # Each run gets its own seed (base_seed + its position) so runs differ but
    # stay reproducible.
    run_plugins = [prob.plugin_id for prob in norm for _ in range(prob.runs)]
    payloads = [
        (
            plugin_id, optimizer_func, eval_id, transport, address, shm_id,
            penalty_handler,
            None if base_seed is None else base_seed + idx,
            args, kwargs,
        )
        for idx, plugin_id in enumerate(run_plugins)
    ]
    nproc = min(len(payloads), os.cpu_count() or 4)
    with multiprocessing.Pool(processes=nproc) as pool:
        pool.map(_run_single_wrapper, payloads)
    return eval_id


# -- plotting ---------------------------------------------------------------

class ConvergencePlot:
    """Convergence panel spec: per-window mean of the averaged best-so-far.

    Constructor args are the rendering knobs; they travel to the Archivist as
    PlotSpec request parameters.

      * windows   — curve resolution (number of bins); None => server default.
      * log_scale — y-axis on a log scale.
      * label     — legend label override (defaults to the plugin id).
    """

    def __init__(self, windows: Optional[int] = None, log_scale: bool = True,
                 label: Optional[str] = None):
        self.windows = windows
        self.log_scale = log_scale
        self.label = label


class ECDFPlot:
    """ECDF panel spec: percentile samples over the pooled value distribution.

    Constructor args travel to the Archivist as PlotSpec request parameters.

      * percentiles         — explicit sample points in [0, 1]; None => default.
      * value_min/value_max — value-axis (x) bounds, e.g. 1e2 .. 1e10.
      * log_scale           — value axis on a log scale.
      * label               — legend label override.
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
    """plots dict -> {plugin_id: (ConvergencePlot|None, ECDFPlot|None)}.

    Accepts ``{plugin_id: [ConvergencePlot(...), ECDFPlot(...)]}`` or a single
    plot object per plugin. Order of plugins is preserved.
    """
    out = {}
    for plugin_id, spec in plots.items():
        items = spec if isinstance(spec, (list, tuple)) else [spec]
        conv = next((p for p in items if isinstance(p, ConvergencePlot)), None)
        ecdf = next((p for p in items if isinstance(p, ECDFPlot)), None)
        out[plugin_id] = (conv, ecdf)
    return out


def _to_plot_specs(norm):
    """{plugin_id: (conv, ecdf)} -> list[PlotSpec] carrying every knob."""
    specs = []
    for plugin_id, (conv, ecdf) in norm.items():
        spec = archivist_pb2.PlotSpec(
            plugin_id=plugin_id,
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
    """Call Archivist.GetPlotData.

    `plots` is either None (=> every plugin in the session, both panels with
    server defaults) or a ``{plugin_id: [ConvergencePlot(...), ECDFPlot(...)]}``
    dict whose plot objects' knobs become PlotSpec request parameters.
    """
    specs = [] if plots is None else _to_plot_specs(_normalise_plots(plots))
    with grpc.insecure_channel(archivist_address) as ch:
        stub = archivist_pb2_grpc.ArchivistStub(ch)
        req = archivist_pb2.PlotRequest(eval_id=eval_id, plugins=specs)
        return stub.GetPlotData(req)


def _render_convergence(ax, name, points, conv: "ConvergencePlot"):
    xs = [p.x for p in points]
    ms = [p.mean for p in points]
    ax.plot(xs, ms, label=conv.label or name)
    if conv.log_scale:
        ax.set_yscale("log")
    ax.set_title(f"{conv.label or name} - Convergence (window mean)")
    ax.set_xlabel("Evaluations")
    ax.grid(True)
    ax.legend()


def _render_ecdf(ax, name, points, ecdf: "ECDFPlot"):
    qs = [p.percentile for p in points]
    vs = [p.value for p in points]
    ax.plot(vs, qs, drawstyle="steps-post", color="orange",
            label=ecdf.label or name)
    if ecdf.log_scale:
        ax.set_xscale("log")
    if ecdf.value_min is not None and ecdf.value_max is not None:
        lo, hi = sorted((ecdf.value_min, ecdf.value_max))
        ax.set_xlim(lo, hi)
    ax.set_title(f"{ecdf.label or name} - ECDF (value distribution)")
    ax.set_xlabel("Value")
    ax.set_ylabel("P(X <= value)")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True)


def plot_results(
    eval_id: str,
    plots,
    archivist_address: str = "localhost:50052",
    output_path: str = "results.png",
    figsize_per_row: tuple = (12, 4),
):
    """Fetch compressed plot data and render one row per plugin.

    `plots` maps each plugin id to a list of plot objects, e.g.::

        plot_results(eval_id, {
            "f1.so": [ConvergencePlot(windows=200), ECDFPlot(value_min=1e2,
                                                             value_max=1e10)],
            "f2.so": [ConvergencePlot(log_scale=False)],
        })

    Each plot object's constructor knobs are sent to the Archivist as request
    parameters and reused to render the panel. Convergence is averaged across a
    plugin's independent runs; the ECDF pools all runs' values.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required for plot_results")
        return

    norm = _normalise_plots(plots)
    data = fetch_plot_data(eval_id, plots, archivist_address)
    if not data.plugins:
        print(f"No data returned for eval_id={eval_id!r}")
        return

    names = [n for n in norm if n in data.plugins]
    n = len(names)
    fig, axes = plt.subplots(
        n, 2,
        figsize=(figsize_per_row[0], figsize_per_row[1] * n),
        squeeze=False,
    )
    fig.suptitle(f"Results for session: {eval_id}", fontsize=16)

    for i, name in enumerate(names):
        pp = data.plugins[name]
        conv, ecdf = norm[name]
        conv_ax, ecdf_ax = axes[i, 0], axes[i, 1]

        if conv is not None and pp.convergence:
            _render_convergence(conv_ax, name, pp.convergence, conv)
        else:
            conv_ax.set_axis_off()

        if ecdf is not None and pp.ecdf:
            _render_ecdf(ecdf_ax, name, pp.ecdf, ecdf)
        else:
            ecdf_ax.set_axis_off()

    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")
