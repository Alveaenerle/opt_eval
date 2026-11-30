"""Archive integrity end-to-end: id validation (A5), logging failures abort
the session (A3), and every run carries a completeness manifest (A4).

`server` is topology 1 (one role=both process); `split_server` is topology 2
(Evaluator and Archivist as separate processes linked over gRPC). Both are
parametrized over the gRPC and SHM transports.
"""
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import grpc
import pytest

import opteval as oe

SPHERE = "sphere"
SRC = str(Path(__file__).resolve().parents[1] / "src")


def _manifest(data_dir, eval_id, run=0, problem=SPHERE):
    p = data_dir / eval_id / problem / f"run_{run}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _wait_manifest_status(data_dir, eval_id, status, run=0, timeout=10.0):
    deadline = time.monotonic() + timeout
    m = None
    while time.monotonic() < deadline:
        m = _manifest(data_dir, eval_id, run)
        if m and m["status"] == status:
            return m
        time.sleep(0.05)
    return m


def _evaluate_until_error(client, timeout=5.0):
    """Keep evaluating until the session reports an error; return it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            client.evaluate([0.5] * 10)
        except RuntimeError as e:
            return e
        time.sleep(0.01)
    return None


# -- A5: identifier validation ----------------------------------------------

def test_traversal_eval_id_rejected(server):
    with pytest.raises(RuntimeError, match="invalid eval-id"):
        with server.make_client(SPHERE, eval_id="../escaped_eval") as c:
            c.evaluate([0.0] * 10)
    assert not (server.data_dir.parent / "escaped_eval").exists()
    assert list(server.data_dir.iterdir()) == []


def test_bad_session_prefix_rejected(server):
    with pytest.raises(grpc.RpcError) as ei:
        oe.create_session(prefix="../x", archivist_address=server.archivist_addr)
    assert ei.value.code() == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.parametrize("eval_id", ["..", "", "a/b"])
def test_plot_data_rejects_bad_eval_id(server, eval_id):
    with pytest.raises(grpc.RpcError) as ei:
        oe.fetch_plot_data(eval_id, archivist_address=server.archivist_addr)
    assert ei.value.code() == grpc.StatusCode.INVALID_ARGUMENT


# -- A4: run completeness ----------------------------------------------------

def test_clean_session_is_complete(server):
    eid = oe.create_session(archivist_address=server.archivist_addr)
    with server.make_client(SPHERE, eval_id=eid) as c:
        for i in range(5):
            c.evaluate([0.1 * i] * 10)
    m = _manifest(server.data_dir, eid)
    assert m["status"] == "complete"
    assert m["evaluations"] == 5
    assert m["reason"] == ""
    pp = oe.fetch_plot_data(eid, archivist_address=server.archivist_addr) \
        .problems[SPHERE]
    assert (pp.runs_used, pp.runs_skipped) == (1, 0)


_CRASHING_CLIENT = r"""
import sys, time
sys.path.insert(0, {src!r})
import opteval as oe
kind, eval_id, target = sys.argv[1], sys.argv[2], sys.argv[3]
if kind == "shm":
    c = oe.ShmEvalClient("sphere", eval_id=eval_id, shm_id=target)
else:
    c = oe.EvalClient("sphere", eval_id=eval_id, address=target)
with c:
    for _ in range(3):
        c.evaluate([1.0] * 10)
    print("READY", flush=True)
    time.sleep(60)
"""


def test_killed_client_run_is_incomplete(server):
    eid = oe.create_session(archivist_address=server.archivist_addr)
    target = server.shm_id if server.transport == "shm" else server.eval_addr
    proc = subprocess.Popen(
        [sys.executable, "-c", _CRASHING_CLIENT.format(src=SRC),
         server.transport, eid, target],
        stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "READY"
        proc.send_signal(signal.SIGKILL)       # crash mid-session
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()

    m = _wait_manifest_status(server.data_dir, eid, "incomplete")
    assert m is not None and m["status"] == "incomplete", m
    assert m["reason"]

    # A later clean run of the same problem is complete; plots use only it.
    with server.make_client(SPHERE, eval_id=eid) as c:
        c.evaluate([0.0] * 10)
    assert _manifest(server.data_dir, eid, run=1)["status"] == "complete"
    pp = oe.fetch_plot_data(eid, archivist_address=server.archivist_addr) \
        .problems[SPHERE]
    assert (pp.runs_used, pp.runs_skipped) == (1, 1)


# -- topology 2 + A3: logging failures surface to the client -----------------

def test_split_topology_complete_run(split_server):
    s = split_server
    eid = oe.create_session(archivist_address=s.archivist_addr)
    with s.make_client(SPHERE, eval_id=eid) as c:
        value, grad = c.evaluate([1.0] * 10, gradient=True)
    assert value == 10.0 and grad == [2.0] * 10
    assert _manifest(s.data_dir, eid)["status"] == "complete"
    pp = oe.fetch_plot_data(eid, archivist_address=s.archivist_addr) \
        .problems[SPHERE]
    assert pp.runs_used == 1 and pp.convergence


def test_archivist_crash_aborts_session(split_server):
    s = split_server
    eid = oe.create_session(archivist_address=s.archivist_addr)
    err = None
    # Even if the caller swallows the evaluate() error, closing the session
    # reports again that the run was not archived.
    with pytest.raises(RuntimeError):
        with s.make_client(SPHERE, eval_id=eid) as c:
            for _ in range(3):
                c.evaluate([1.0] * 10)
            # Kill only once the archivist has opened the run (logging is
            # asynchronous to the evaluate() replies).
            assert _wait_manifest_status(s.data_dir, eid, "running")
            s.kill_archivist()
            err = _evaluate_until_error(c)
    assert err is not None, "session kept answering after the archivist died"
    # The archivist died mid-run, so its manifest never left "running" and the
    # run will be skipped by plot aggregation.
    assert _manifest(s.data_dir, eid)["status"] == "running"


def test_unreachable_archivist_fails_session(split_server):
    s = split_server
    s.kill_archivist()
    with pytest.raises(RuntimeError):
        with s.make_client(SPHERE, eval_id="manual-eval-id") as c:
            err = _evaluate_until_error(c)
            if err is not None:
                raise err


def test_unlogged_session_needs_no_archivist(split_server):
    s = split_server
    s.kill_archivist()
    with s.make_client(SPHERE, eval_id="") as c:   # no eval-id => not logged
        for _ in range(20):
            assert c.evaluate([1.0] * 10) == 10.0


def test_server_shutdown_mid_session(server):
    """SIGTERM with a client mid-session: the server exits within its grace
    period, the client gets an error instead of hanging, and the run is
    stored as incomplete."""
    eid = oe.create_session(archivist_address=server.archivist_addr)
    with pytest.raises(RuntimeError):
        with server.make_client(SPHERE, eval_id=eid) as c:
            c.evaluate([1.0] * 10)
            server.proc.send_signal(signal.SIGTERM)
            err = _evaluate_until_error(c, timeout=15.0)
            assert err is not None, "client never noticed the shutdown"
            raise err
    server.proc.wait(timeout=15)
    m = _manifest(server.data_dir, eid)
    assert m["status"] == "incomplete", m


# -- OptViz is started and stopped by the Archivist ---------------------------

def test_archivist_runs_optviz(tmp_path):
    """With the optviz option the Archivist starts the viewer, the viewer
    answers with the Archivist's data, and stopping the server stops it."""
    import shutil
    import socket
    import urllib.request
    from conftest import _binaries, _free_port, _launch, _stop, _wait_for_tags

    optviz = Path(__file__).resolve().parents[2] / "optviz"
    if shutil.which("node") is None or not (optviz / "node_modules").is_dir():
        pytest.skip("Node.js or OptViz dependencies not installed")
    binary, _ = _binaries()
    arch_port, web_port = _free_port(), _free_port()
    (tmp_path / "results" / "eval-x" / "sphere").mkdir(parents=True)
    cfg = tmp_path / "archivist.json"
    cfg.write_text(json.dumps({
        "role": "archivist",
        # Relative paths are taken relative to the config file's directory.
        "archivist": {"listen": "127.0.0.1", "port": arch_port, "data_dir": "results",
                      "optviz": {"port": web_port, "dir": str(optviz)}},
    }))
    log = tmp_path / "archivist.log"
    proc = _launch(binary, cfg, log)
    try:
        _wait_for_tags(log, ["[Archivist] Listening", "OptViz started"], proc)
        deadline = time.monotonic() + 15
        while True:
            try:
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{web_port}/api/sessions", timeout=2) as r:
                    sessions = json.load(r)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.1)
        assert sessions == [{"eval_id": "eval-x", "problems": ["sphere"]}]
    finally:
        _stop(proc)
    assert "OptViz stopped" in log.read_text()
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", web_port)) != 0   # nothing listens now

