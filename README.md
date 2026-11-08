# opteval

Python client for the OptEval server. One `evaluate(vector) -> float` API over
either transport (the transport is auto-detected):

- `EvalClient` — gRPC bidi-stream Evaluate.
- `ShmEvalClient` — POSIX shared memory under `/dev/shm` (Linux).

Plus session helpers (`create_session`, `list_sessions`), a parallel multi-run
driver (`run_suite`), bound-aware penalties (`ViolationPenalty`), and plotting
(`plot_results`).

## Install

```sh
pip install -e .            # runtime: grpcio, protobuf
pip install -e '.[plot]'    # + matplotlib, numpy for plot_results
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
