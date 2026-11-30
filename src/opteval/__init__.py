"""OptEval client: run black-box optimization experiments on an OptEval server.

The objective functions run on the server; an algorithm is a Python
function that receives a session object and calls ``client.evaluate(x)``::

    import random
    import opteval as oe

    def random_search(client, budget):
        info = client.info                    # dimension, bounds, optimum, ...
        for _ in range(budget):
            client.evaluate([random.uniform(info.lower, info.upper)
                             for _ in range(info.dimension)])

    if __name__ == "__main__":
        eval_id = oe.run_suite([oe.Problem("f8", runs=15)],
                               random_search, 10_000, prefix="random")
        oe.export_results(eval_id, output_dir="report")

Main entry points: :func:`run_suite` runs an experiment, :func:`export_results`
writes plots and tests to files, :class:`EvalClient` / :class:`ShmEvalClient`
are the sessions an algorithm receives.
"""

from ._shm_client import ShmEvalClient
from .client import (
    BoundsPenalty,
    ConvergencePlot,
    ECDFPlot,
    EvalClient,
    FlatPenalty,
    Problem,
    ProblemInfo,
    QuadraticPenalty,
    ViolationPenalty,
    compare_sessions,
    create_session,
    detect_transport,
    export_results,
    fetch_plot_data,
    list_sessions,
    load_catalog,
    run_suite,
)

__all__ = [
    "BoundsPenalty",
    "ConvergencePlot",
    "ECDFPlot",
    "EvalClient",
    "FlatPenalty",
    "Problem",
    "ProblemInfo",
    "QuadraticPenalty",
    "ViolationPenalty",
    "ShmEvalClient",
    "compare_sessions",
    "create_session",
    "detect_transport",
    "export_results",
    "fetch_plot_data",
    "list_sessions",
    "load_catalog",
    "run_suite",
]
