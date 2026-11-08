"""pytest fixtures for OptEval end-to-end tests.

Each test runs against a freshly launched server, parametrized over both
Evaluator transports (gRPC and shared memory). The server binary and plugins
come from the sibling OptEval-Server checkout (override with env
OPTEVAL_SERVER_DIR); if they aren't built, the e2e tests are skipped.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import pytest

# Import opteval from source (not relying on an installed package).
_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))


def _server_dir() -> Path:
    env = os.environ.get("OPTEVAL_SERVER_DIR")
    if env:
        return Path(env).resolve()
    return (_REPO.parent / "OptEval-Server").resolve()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass
class ServerHandle:
    transport: str
    eval_addr: str          # host:port for gRPC Evaluator ("" for shm)
    archivist_addr: str
    shm_id: str
    data_dir: Path

    def make_client(self, plugin_id, eval_id="", penalty_handler=None):
        import opteval as oe
        if self.transport == "shm":
            return oe.ShmEvalClient(plugin_id, eval_id=eval_id,
                                    shm_id=self.shm_id,
                                    penalty_handler=penalty_handler)
        return oe.EvalClient(plugin_id, eval_id=eval_id, address=self.eval_addr,
                             penalty_handler=penalty_handler)


def _write_config(path: Path, transport, arch_port, eval_port, shm_id,
                  plugins_dir, data_dir):
    evaluator = {
        "transport": transport,
        "shm_id": shm_id,
        "max_concurrent_sessions": 16,
        "plugins_dir": str(plugins_dir),
        "archivist_addr": f"localhost:{arch_port}",
    }
    if transport == "grpc":
        evaluator["listen"] = "127.0.0.1"
        evaluator["port"] = eval_port
    cfg = {
        "role": "both",
        "evaluator": evaluator,
        "archivist": {"listen": "127.0.0.1", "port": arch_port,
                      "data_dir": str(data_dir)},
    }
    import json
    path.write_text(json.dumps(cfg, indent=2))


def _wait_ready(log_path: Path, transport, proc, timeout=20.0):
    eval_tag = "[SHM-Evaluator] Listening" if transport == "shm" \
        else "[Evaluator] Listening"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"server exited early (code {proc.returncode}):\n"
                f"{log_path.read_text()}")
        if log_path.exists():
            txt = log_path.read_text()
            if eval_tag in txt and "[Archivist] Listening" in txt:
                return
        time.sleep(0.05)
    raise TimeoutError(f"server not ready in {timeout}s:\n{log_path.read_text()}")


@pytest.fixture(params=["grpc", "shm"])
def server(request, tmp_path):
    transport = request.param
    sdir = _server_dir()
    binary = sdir / "build" / "opt_eval_server"
    plugins = sdir / "plugins"
    if not binary.exists():
        pytest.skip(f"server binary not built: {binary}")
    if not (plugins / "sphere.so").exists():
        pytest.skip(f"sphere.so not built under {plugins}")

    arch_port = _free_port()
    eval_port = _free_port() if transport == "grpc" else 0
    shm_id = f"opteval_test_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    data_dir = tmp_path / "results"
    data_dir.mkdir()
    cfg_path = tmp_path / "config.json"
    _write_config(cfg_path, transport, arch_port, eval_port, shm_id,
                  plugins, data_dir)

    log_path = tmp_path / "server.log"
    with open(log_path, "wb") as log:
        proc = subprocess.Popen([str(binary), f"--config={cfg_path}"],
                                stdout=log, stderr=subprocess.STDOUT)
    try:
        _wait_ready(log_path, transport, proc)
        yield ServerHandle(
            transport=transport,
            eval_addr=f"localhost:{eval_port}",
            archivist_addr=f"localhost:{arch_port}",
            shm_id=shm_id,
            data_dir=data_dir,
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        # SHM leftovers if the server was killed uncleanly.
        for suffix in ("_connect",):
            p = Path(f"/dev/shm/{shm_id}{suffix}")
            if p.exists():
                p.unlink()
        for p in Path("/dev/shm").glob(f"{shm_id}_session_*"):
            try:
                p.unlink()
            except OSError:
                pass
