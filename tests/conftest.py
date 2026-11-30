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
    proc: subprocess.Popen = None   # the server process (role=both / evaluator)

    def make_client(self, problem_id, eval_id="", penalty_handler=None, **kwargs):
        import opteval as oe
        if self.transport == "shm":
            return oe.ShmEvalClient(problem_id, eval_id=eval_id,
                                    shm_id=self.shm_id,
                                    penalty_handler=penalty_handler, **kwargs)
        return oe.EvalClient(problem_id, eval_id=eval_id, address=self.eval_addr,
                             penalty_handler=penalty_handler, **kwargs)


def _write_config(path: Path, transport, arch_port, eval_port, shm_id,
                  plugins_dir, data_dir, max_sessions=16):
    evaluator = {
        "transport": transport,
        "shm_id": shm_id,
        "max_concurrent_sessions": max_sessions,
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
                      "data_dir": str(data_dir), "optviz": False},
    }
    import json
    path.write_text(json.dumps(cfg, indent=2))


def _wait_for_tags(log_path: Path, tags, proc, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"server exited early (code {proc.returncode}):\n"
                f"{log_path.read_text()}")
        if log_path.exists():
            txt = log_path.read_text()
            if all(t in txt for t in tags):
                return
        time.sleep(0.05)
    raise TimeoutError(f"server not ready in {timeout}s:\n{log_path.read_text()}")


def _eval_tag(transport):
    return "[SHM-Evaluator] Listening" if transport == "shm" \
        else "[Evaluator] Listening"


def _binaries():
    sdir = _server_dir()
    binary = sdir / "build" / "opt_eval_server"
    plugins = sdir / "plugins"
    if not binary.exists():
        pytest.skip(f"server binary not built: {binary}")
    if not (plugins / "sphere.so").exists():
        pytest.skip(f"sphere.so not built under {plugins}")
    return binary, plugins


def _launch(binary, cfg_path: Path, log_path: Path):
    with open(log_path, "wb") as log:
        return subprocess.Popen([str(binary), f"--config={cfg_path}"],
                                stdout=log, stderr=subprocess.STDOUT)


def _stop(proc):
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _cleanup_shm(shm_id):
    # SHM leftovers if the server was killed uncleanly.
    p = Path(f"/dev/shm/{shm_id}_connect")
    if p.exists():
        p.unlink()
    for p in Path("/dev/shm").glob(f"{shm_id}_session_*"):
        try:
            p.unlink()
        except OSError:
            pass


def _both_server(transport, tmp_path, max_sessions=16):
    binary, plugins = _binaries()

    arch_port = _free_port()
    eval_port = _free_port() if transport == "grpc" else 0
    shm_id = f"opteval_test_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    data_dir = tmp_path / "results"
    data_dir.mkdir()
    cfg_path = tmp_path / "config.json"
    _write_config(cfg_path, transport, arch_port, eval_port, shm_id,
                  plugins, data_dir, max_sessions)

    log_path = tmp_path / "server.log"
    proc = _launch(binary, cfg_path, log_path)
    try:
        _wait_for_tags(log_path, [_eval_tag(transport), "[Archivist] Listening"],
                       proc)
        yield ServerHandle(
            transport=transport,
            eval_addr=f"localhost:{eval_port}",
            archivist_addr=f"localhost:{arch_port}",
            shm_id=shm_id,
            data_dir=data_dir,
            proc=proc,
        )
    finally:
        _stop(proc)
        _cleanup_shm(shm_id)


@pytest.fixture(params=["grpc", "shm"])
def server(request, tmp_path):
    """Topology 1: one process, role=both (Evaluator + Archivist)."""
    yield from _both_server(request.param, tmp_path)


@pytest.fixture(params=["grpc", "shm"])
def small_server(request, tmp_path):
    """Like `server`, but with room for only two concurrent sessions."""
    yield from _both_server(request.param, tmp_path, max_sessions=2)


@dataclass
class SplitHandle(ServerHandle):
    archivist_proc: subprocess.Popen = None
    evaluator_log: Path = None

    def kill_archivist(self):
        """Simulate an archivist crash (SIGKILL: no clean shutdown)."""
        self.archivist_proc.kill()
        self.archivist_proc.wait(timeout=5)


@pytest.fixture(params=["grpc", "shm"])
def split_server(request, tmp_path):
    """Topology 2: Evaluator and Archivist as separate processes (gRPC link).

    The Archivist runs as its own process, as it would on a remote machine.
    """
    transport = request.param
    binary, plugins = _binaries()
    import json

    arch_port = _free_port()
    eval_port = _free_port() if transport == "grpc" else 0
    shm_id = f"opteval_test_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    data_dir = tmp_path / "results"
    data_dir.mkdir()

    arch_cfg = tmp_path / "archivist.json"
    arch_cfg.write_text(json.dumps({
        "role": "archivist",
        "archivist": {"listen": "127.0.0.1", "port": arch_port,
                      "data_dir": str(data_dir), "optviz": False},
    }))
    evaluator = {
        "transport": transport, "shm_id": shm_id,
        "max_concurrent_sessions": 16, "plugins_dir": str(plugins),
        "archivist_addr": f"localhost:{arch_port}",
    }
    if transport == "grpc":
        evaluator.update(listen="127.0.0.1", port=eval_port)
    eval_cfg = tmp_path / "evaluator.json"
    eval_cfg.write_text(json.dumps({"role": "evaluator",
                                    "evaluator": evaluator}))

    arch_log = tmp_path / "archivist.log"
    eval_log = tmp_path / "evaluator.log"
    arch_proc = _launch(binary, arch_cfg, arch_log)
    eval_proc = None
    try:
        _wait_for_tags(arch_log, ["[Archivist] Listening"], arch_proc)
        eval_proc = _launch(binary, eval_cfg, eval_log)
        _wait_for_tags(eval_log, [_eval_tag(transport)], eval_proc)
        yield SplitHandle(
            transport=transport,
            eval_addr=f"localhost:{eval_port}",
            archivist_addr=f"localhost:{arch_port}",
            shm_id=shm_id,
            data_dir=data_dir,
            proc=eval_proc,
            archivist_proc=arch_proc,
            evaluator_log=eval_log,
        )
    finally:
        if eval_proc is not None:
            _stop(eval_proc)
        _stop(arch_proc)
        _cleanup_shm(shm_id)
