#!/usr/bin/env bash
# Regenerate the bundled gRPC stubs from the server's .proto files.
# Run from the opteval repo root after the server's protos change.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
SERVER_PROTO_DIR="${1:-$HERE/../OptEval-Server/src/proto}"
PROTO_OUT="$HERE/src/opteval/_proto"

if [[ ! -d "$SERVER_PROTO_DIR" ]]; then
    echo "Server proto dir not found: $SERVER_PROTO_DIR" >&2
    exit 1
fi

mkdir -p "$PROTO_OUT"
cp "$SERVER_PROTO_DIR"/evaluator.proto "$SERVER_PROTO_DIR"/archivist.proto "$PROTO_OUT/"

python3 -m grpc_tools.protoc \
    -I "$PROTO_OUT" \
    --python_out="$PROTO_OUT" \
    --grpc_python_out="$PROTO_OUT" \
    "$PROTO_OUT"/evaluator.proto "$PROTO_OUT"/archivist.proto

# Generated *_pb2_grpc.py uses bare imports; rewrite to package-relative.
sed -i \
    -e 's/^import evaluator_pb2/from . import evaluator_pb2/' \
    -e 's/^import archivist_pb2/from . import archivist_pb2/' \
    "$PROTO_OUT"/*_pb2_grpc.py

touch "$PROTO_OUT/__init__.py"
echo "Regenerated stubs in $PROTO_OUT"
