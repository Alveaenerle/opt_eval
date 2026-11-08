"""End-to-end tests over a live server, for both transports (gRPC and SHM).

The `server` fixture (conftest.py) is parametrized, so every test here runs
once per transport.
"""
import random
import time

import opteval as oe

SPHERE = "sphere.so"          # dim 10, bounds [-5, 5], f(x) = sum x_i^2


def _rand_search(client, n=20):
    """Module-level so multiprocessing.Pool can pickle it (run_suite)."""
    best = float("inf")
    for _ in range(n):
        v = [random.uniform(-5, 5) for _ in range(10)]
        best = min(best, client.evaluate(v))
    return best


def _wait_for_runs(plugin_dir, count, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if plugin_dir.is_dir():
            files = sorted(plugin_dir.glob("run_*.dat"))
            if len(files) >= count:
                return files
        time.sleep(0.05)
    return sorted(plugin_dir.glob("run_*.dat")) if plugin_dir.is_dir() else []


def test_detect_transport(server):
    assert oe.detect_transport(server.shm_id) == server.transport


def test_create_session(server):
    eid = oe.create_session(prefix="t", archivist_address=server.archivist_addr)
    assert eid.startswith("t-")


def test_evaluate_in_bounds(server):
    eid = oe.create_session(archivist_address=server.archivist_addr)
    with server.make_client(SPHERE, eval_id=eid) as c:
        assert c.evaluate([1.0] * 10) == 10.0          # 10 * 1^2
        assert c.evaluate([0.0] * 10) == 0.0


def test_out_of_bounds_violation_penalty(server):
    eid = oe.create_session(archivist_address=server.archivist_addr)
    pen = oe.ViolationPenalty(base=1e6, factor=1e6)
    with server.make_client(SPHERE, eval_id=eid, penalty_handler=pen) as c:
        # x0=7 -> viol 2, x1=-9 -> viol 4; penalty = 1e6 + 1e6*(2^2 + 4^2)
        got = c.evaluate([7.0, -9.0] + [0.0] * 8)
    assert got == 1e6 + 1e6 * (4.0 + 16.0)


def test_out_of_bounds_flat_penalty(server):
    eid = oe.create_session(archivist_address=server.archivist_addr)
    with server.make_client(SPHERE, eval_id=eid,
                            penalty_handler=oe.FlatPenalty(1e10)) as c:
        assert c.evaluate([7.0, -9.0] + [0.0] * 8) == 1e10


def test_dimension_mismatch_raises(server):
    eid = oe.create_session(archivist_address=server.archivist_addr)
    with server.make_client(SPHERE, eval_id=eid) as c:
        try:
            c.evaluate([0.0] * 7)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError on wrong dimension")


def test_run_suite_and_plot_data(server):
    eid = oe.run_suite([oe.Problem(SPHERE, runs=3)], _rand_search,
                       prefix="suite", address=server.eval_addr,
                       shm_id=server.shm_id,
                       archivist_address=server.archivist_addr, base_seed=0)

    files = _wait_for_runs(server.data_dir / eid / SPHERE, 3)
    assert [f.name for f in files] == ["run_0.dat", "run_1.dat", "run_2.dat"]

    data = oe.fetch_plot_data(
        eid, {SPHERE: [oe.ConvergencePlot(windows=10), oe.ECDFPlot()]},
        archivist_address=server.archivist_addr)
    pp = data.plugins[SPHERE]
    assert len(pp.convergence) > 0
    assert len(pp.ecdf) > 0


def test_gradient_available(server):
    eid = oe.create_session(archivist_address=server.archivist_addr)
    x = [1.0, -2.0, 3.0, 0.5, -0.5, 2.0, -1.0, 4.0, -3.0, 0.0]
    with server.make_client(SPHERE, eval_id=eid) as c:
        val, grad = c.evaluate(x, gradient=True)
    assert val == sum(v * v for v in x)
    assert grad == [2.0 * v for v in x]   # d/dx_i sum(x^2) = 2 x_i


def test_gradient_unavailable_plugin(server):
    # f2.so exposes no get_gradient -> grad is None, value still returned.
    eid = oe.create_session(archivist_address=server.archivist_addr)
    with server.make_client("f2.so", eval_id=eid) as c:
        val, grad = c.evaluate([0.1] * 10, gradient=True)
    assert isinstance(val, float)
    assert grad is None


def test_gradient_not_requested_returns_scalar(server):
    eid = oe.create_session(archivist_address=server.archivist_addr)
    with server.make_client(SPHERE, eval_id=eid) as c:
        out = c.evaluate([1.0] * 10)             # gradient=False default
    assert out == 10.0


def test_list_sessions(server):
    eid = oe.create_session(prefix="ls", archivist_address=server.archivist_addr)
    with server.make_client(SPHERE, eval_id=eid) as c:
        c.evaluate([1.0] * 10)
    time.sleep(0.3)  # let the run file land before listing
    sessions = dict(oe.list_sessions(archivist_address=server.archivist_addr))
    assert eid in sessions
    assert SPHERE in sessions[eid]
