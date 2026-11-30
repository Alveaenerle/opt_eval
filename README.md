# opteval

Python client for the OptEval server. One `evaluate(vector) -> float` API over
either transport (the transport is auto-detected):

- `EvalClient` — gRPC bidi-stream Evaluate.
- `ShmEvalClient` — POSIX shared memory under `/dev/shm` (Linux).

With `evaluate(x, gradient=True)` it returns `(value, grad)`; `grad` is `None`
when the problem has no analytic gradient or `x` is outside the domain.

Docstrings document every public name (shown on hover in editors such as VS
Code when the interpreter is the one with `opteval` installed).

Problems are identified by their id in the server's catalog
(`OptEval-Server/plugins/problems.json`), e.g. `"f8"` or `"f8-40d"`;
`oe.load_catalog(path)` reads it to pick problems in a script. After a session
opens, `client.info` describes the task: `problem_id`, `plugin`, `name`,
`description`, `dimension`, the box bounds `lower` / `upper`, `optimum` (may be
`None`) and `has_gradient`.

Plus session helpers (`create_session`, `list_sessions`), a parallel multi-run
driver (`run_suite`), bound-aware penalties (`ViolationPenalty`) and result
export (`export_results`).

## Running an experiment

```python
import random
import opteval as oe

def random_search(client, budget=1000):
    info = client.info
    best = float("inf")
    for _ in range(budget):
        x = [random.uniform(info.lower, info.upper) for _ in range(info.dimension)]
        best = min(best, client.evaluate(x))
    return best

if __name__ == "__main__":
    eval_id = oe.run_suite([oe.Problem("sphere", runs=15)], random_search,
                           prefix="random", base_seed=0)
```

Each run is its own process and session. Run *i* of the suite is seeded with
`base_seed + i`; the seed and the run's number are stored in its manifest and
the run file is `run_<k>.dat` for the *k*-th run of its problem, so repeating
the suite reproduces every file. `max_parallel` caps the number of concurrent
runs; runs beyond the server's session limit wait for a free slot.

## Exporting results

One call writes the plots and the statistical comparison to files:

```python
a = oe.run_suite(problems, algo_a, prefix="a")
b = oe.run_suite(problems, algo_b, prefix="b")

oe.export_results({
    a: ["convergence"],                                      # one session
    b: ["ecdf"],
    (a, b): ["convergence", "runtime-ecdf", "mann-whitney"], # overlaid, compared
}, output_dir="report")
```

A key is one eval-id or a tuple of eval-ids; the value lists what to export:

| item | result |
| --- | --- |
| `"convergence"` | mean best-so-far value against evaluations |
| `"ecdf"` | distribution of all evaluated values |
| `"runtime-ecdf"` | share of (run, target) pairs reached against evaluations, for the targets optimum + 1e2 ... 1e-8, plus `<name>_targets.txt` with reached targets and expected running times; needs the optimum in the catalog |
| `"mann-whitney"` | pairwise two-sided Mann-Whitney U test on the best value of each complete run (`<name>_mann-whitney.txt`); needs at least two sessions |

The plots go to `<name>.png`, one row per problem. `oe.export_results(a)` and
`oe.export_results([a, b])` export everything that applies. Pass
`oe.ConvergencePlot(...)` / `oe.ECDFPlot(...)` instead of the strings to change
resolution, scales or the value range. The numbers behind the files are
available from `fetch_plot_data` and `compare_sessions`.

## Install

```sh
pip install -e .            # runtime: grpcio, protobuf
pip install -e '.[plot]'    # + matplotlib, numpy for plots
```

## Regenerating gRPC stubs

The bundled stubs under `src/opteval/_proto/` are generated from the server's
`.proto`. After the server's protos change:

```sh
scripts/regen_protos.sh                      # defaults to ../OptEval-Server/src/proto
scripts/regen_protos.sh /path/to/src/proto   # or an explicit proto dir
```

## Test

End-to-end tests launch a real server (from the sibling `OptEval-Server`
checkout, built) on free ports and run against both transports:

```sh
pip install -e '.[test]'
pytest                       # override server location with OPTEVAL_SERVER_DIR
```

Tests skip automatically if the server binary / `sphere.so` are not built.
They cover both deployment topologies (one `role=both` process, and a separate
Evaluator and Archivist process) as well as archive integrity: invalid ids are
rejected, a crashed client or server leaves an `incomplete` run, and a lost
Archivist aborts the session instead of silently dropping results.

## Errors a session can raise

Besides `ValueError` for a dimension mismatch, `evaluate()` and leaving the
`with` block raise `RuntimeError` when the run cannot be archived completely
(Archivist unreachable or failed, server shutting down). The run is then
stored as `incomplete` and left out of plots.
