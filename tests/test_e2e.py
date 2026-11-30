"""End-to-end tests over a live server, for both transports (gRPC and SHM).

The `server` fixture (conftest.py) is parametrized, so every test here runs
once per transport.
"""
import os
import random
from pathlib import Path
import time

import pytest

import opteval as oe

SPHERE = "sphere"             # dim 10, bounds [-5, 5], f(x) = sum x_i^2


def _rand_search(client, n=20):
    """Module-level so multiprocessing.Pool can pickle it (run_suite)."""
    best = float("inf")
    for _ in range(n):
        v = [random.uniform(-5, 5) for _ in range(10)]
        best = min(best, client.evaluate(v))
    return best


def _wait_for_runs(problem_dir, count, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if problem_dir.is_dir():
            files = sorted(problem_dir.glob("run_*.dat"))
            if len(files) >= count:
                return files
        time.sleep(0.05)
    return sorted(problem_dir.glob("run_*.dat")) if problem_dir.is_dir() else []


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
    pp = data.problems[SPHERE]
    assert len(pp.convergence) > 0
    assert len(pp.ecdf) > 0


def _runs(data_dir, eval_id, count=4):
    """{run file name: (values as text, seed from the manifest)}."""
    import json
    files = _wait_for_runs(data_dir / eval_id / SPHERE, count)
    return {f.name: (f.read_text(),
                     json.loads(f.with_suffix(".json").read_text())["seed"])
            for f in files}


def test_run_suite_is_reproducible(server):
    def suite(seed):
        eid = oe.run_suite([oe.Problem(SPHERE, runs=4)], _rand_search,
                           prefix="repro", address=server.eval_addr,
                           shm_id=server.shm_id,
                           archivist_address=server.archivist_addr,
                           base_seed=seed)
        return _runs(server.data_dir, eid)

    first, again, other = suite(7), suite(7), suite(8)
    values = [v for v, _ in first.values()]
    assert len(set(values)) == 4                 # runs differ from each other
    # run_<k> always holds the run seeded with base_seed + k ...
    assert {name: seed for name, (_, seed) in first.items()} == {
        f"run_{k}.dat": 7 + k for k in range(4)}
    assert first == again                        # ... so files match one to one
    assert first["run_1.dat"][0] == other["run_0.dat"][0]   # both seeded with 8
    assert first["run_0.dat"][0] != other["run_0.dat"][0]


def test_problem_info(server):
    with server.make_client(SPHERE) as c:
        info = c.info
    assert (info.problem_id, info.plugin, info.name) == (SPHERE, "sphere.so", "Sphere")
    assert info.dimension == 10
    assert (info.lower, info.upper) == (-5.0, 5.0)
    assert info.optimum == 0.0
    assert info.has_gradient
    assert "separable" in info.description


def test_same_plugin_in_another_dimension(server):
    # sphere-40d is the same plugin as sphere, made a 40-dimensional task by
    # the catalog.
    with server.make_client("sphere-40d") as c:
        assert (c.info.plugin, c.info.dimension) == ("sphere.so", 40)
        assert c.evaluate([1.0] * 40) == 40.0
        value, grad = c.evaluate([0.5] * 40, gradient=True)
        assert value == 10.0 and grad == [1.0] * 40
        with pytest.raises(ValueError):
            c.evaluate([1.0] * 10)


def test_unknown_problem_rejected(server):
    with pytest.raises(RuntimeError, match="unknown problem"):
        with server.make_client("no-such-problem"):
            pass


def test_run_meta_in_manifest(server):
    import json
    eid = oe.create_session(archivist_address=server.archivist_addr)
    with server.make_client(SPHERE, eval_id=eid, run_index=3, seed=42) as c:
        c.evaluate([1.0] * 10)
    with server.make_client(SPHERE, eval_id=eid) as c:   # no number: next free
        c.evaluate([1.0] * 10)
    m = json.loads((server.data_dir / eid / SPHERE / "run_3.json").read_text())
    assert (m["run"], m["seed"], m["status"]) == (3, 42, "complete")
    assert (m["problem_id"], m["plugin"], m["name"]) == (SPHERE, "sphere.so", "Sphere")
    assert (m["dimension"], m["bounds"], m["optimum"]) == (10, [-5, 5], 0)
    auto = json.loads((server.data_dir / eid / SPHERE / "run_4.json").read_text())
    assert auto["seed"] is None


def test_fixed_target_data(server):
    # One run that walks towards the optimum: f = 10 * x^2 for x = 1, 0.05, 0.
    eid = oe.create_session(archivist_address=server.archivist_addr)
    with server.make_client(SPHERE, eval_id=eid) as c:
        for x in (1.0, 9.0, 0.05, 0.0):    # 9.0 is out of bounds: no value
            c.evaluate([x] * 10)
    pp = oe.fetch_plot_data(eid, archivist_address=server.archivist_addr) \
        .problems[SPHERE]
    assert (pp.name, pp.has_optimum, pp.optimum) == ("Sphere", True, 0.0)
    # The rejected point keeps its place: the run has 4 evaluations.
    assert pp.convergence[-1].x == 4 and pp.convergence[-1].mean == 0.0
    by_precision = {round(t.precision, 12): t for t in pp.targets}
    assert by_precision[10.0].ert == 1       # f = 10 at evaluation 1
    assert by_precision[0.1].ert == 3        # f = 0.025 at evaluation 3
    assert by_precision[0.01].ert == 4
    assert by_precision[1e-8].ert == 4       # f = 0 at evaluation 4
    assert all(t.runs_reached == 1 for t in pp.targets)
    assert pp.runtime_ecdf[-1].evaluations == 4
    assert pp.runtime_ecdf[-1].fraction == 1.0


def test_session_limit(small_server):
    s = small_server
    with s.make_client(SPHERE) as a, s.make_client(SPHERE) as b:
        assert a.evaluate([0.0] * 10) == b.evaluate([0.0] * 10) == 0.0
        with pytest.raises(RuntimeError, match="session limit reached"):
            with s.make_client(SPHERE):
                pass
    with s.make_client(SPHERE) as c:          # a slot is free again
        assert c.evaluate([0.0] * 10) == 0.0


def test_run_suite_waits_for_slots(small_server):
    s = small_server
    eid = oe.run_suite([oe.Problem(SPHERE, runs=6)], _rand_search,
                       prefix="slots", address=s.eval_addr, shm_id=s.shm_id,
                       archivist_address=s.archivist_addr)
    pp = oe.fetch_plot_data(eid, archivist_address=s.archivist_addr) \
        .problems[SPHERE]
    assert (pp.runs_used, pp.runs_skipped) == (6, 0)


def test_killed_server_fails_client(server):
    with pytest.raises(RuntimeError):
        with server.make_client(SPHERE) as c:
            assert c.evaluate([0.0] * 10) == 0.0
            server.proc.kill()
            server.proc.wait(timeout=5)
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                c.evaluate([0.0] * 10)        # must raise, not hang
            pytest.fail("client kept working without a server")


def test_gradient_available(server):
    eid = oe.create_session(archivist_address=server.archivist_addr)
    x = [1.0, -2.0, 3.0, 0.5, -0.5, 2.0, -1.0, 4.0, -3.0, 0.0]
    with server.make_client(SPHERE, eval_id=eid) as c:
        val, grad = c.evaluate(x, gradient=True)
    assert val == sum(v * v for v in x)
    assert grad == [2.0 * v for v in x]   # d/dx_i sum(x^2) = 2 x_i


CATALOG = (Path(__file__).resolve().parents[2] / "OptEval-Server" / "plugins"
           / "problems.json")


def test_plugin_gradients_match_finite_differences(server):
    """Every problem that declares a gradient returns the true derivative."""
    problems = sorted(oe.load_catalog(str(CATALOG)))
    rng = random.Random(3)
    checked = []
    for problem in problems:
        with server.make_client(problem) as c:
            if not c.info.has_gradient:
                continue
            checked.append(problem)
            n = c.info.dimension
            for _ in range(3):
                x = [rng.uniform(-4, 4) for _ in range(n)]
                fx, grad = c.evaluate(x, gradient=True)
                for i in range(n):
                    h = 1e-6 * max(1.0, abs(x[i]))
                    up, down = list(x), list(x)
                    up[i] += h
                    down[i] -= h
                    numeric = (c.evaluate(up) - c.evaluate(down)) / (2 * h)
                    # Rounding error of the difference quotient grows with |f|.
                    tol = 1e-4 * max(1.0, abs(numeric)) + 1e-14 * abs(fx) / h
                    assert abs(grad[i] - numeric) <= tol, \
                        (problem, i, grad[i], numeric)
    assert len(checked) >= 10, checked


def test_gradient_unavailable_plugin(server):
    # f7 (steps) has no gradient -> grad is None, value still returned.
    eid = oe.create_session(archivist_address=server.archivist_addr)
    with server.make_client("f7", eval_id=eid) as c:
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


def _session_with_runs(server, prefix, points):
    """One session, one complete run per point (each run evaluates one point)."""
    eid = oe.create_session(prefix=prefix, archivist_address=server.archivist_addr)
    for x in points:
        with server.make_client(SPHERE, eval_id=eid) as c:
            c.evaluate([x] * 10)
    return eid


def test_compare_sessions(server):
    # A's runs all end below B's: U = 9 of 9 pairs, exact two-sided
    # p = 2 / C(6, 3) = 0.1.
    a = _session_with_runs(server, "cmpa", [0.1, 0.2, 0.3])
    b = _session_with_runs(server, "cmpb", [2.0, 2.1, 2.2])
    deadline = time.monotonic() + 5.0
    while True:
        res = oe.compare_sessions(a, b, archivist_address=server.archivist_addr)
        c = res.get(SPHERE)
        if (c and c.runs_a == 3 and c.runs_b == 3) or time.monotonic() > deadline:
            break
        time.sleep(0.05)
    assert c is not None and c.runs_a == 3 and c.runs_b == 3
    assert c.u == 9.0
    assert c.exact
    assert abs(c.p_value - 0.1) < 1e-12
    assert abs(c.median_a - 10 * 0.2 ** 2) < 1e-12

    flipped = oe.compare_sessions(b, a, archivist_address=server.archivist_addr)[SPHERE]
    assert flipped.u == 0.0 and abs(flipped.p_value - 0.1) < 1e-12



def test_export_results(server, tmp_path):
    pytest.importorskip("matplotlib")
    a = _session_with_runs(server, "expa", [0.1, 0.2, 0.3])
    b = _session_with_runs(server, "expb", [2.0, 2.1, 2.2])
    time.sleep(0.3)  # let the run manifests land
    out = tmp_path / "report"
    written = oe.export_results(
        {a: ["convergence"],
         (a, b): ["convergence", "ecdf", "runtime-ecdf", "mann-whitney"]},
        output_dir=str(out), archivist_address=server.archivist_addr)
    assert sorted(p.name for p in out.iterdir()) == sorted(
        [f"{a}.png", f"{a}_vs_{b}.png", f"{a}_vs_{b}_targets.txt",
         f"{a}_vs_{b}_mann-whitney.txt"])
    assert len(written) == 4
    targets = (out / f"{a}_vs_{b}_targets.txt").read_text()
    assert "sphere (Sphere), optimum 0" in targets and "3/3" in targets
    text = (out / f"{a}_vs_{b}_mann-whitney.txt").read_text()
    assert SPHERE in text and "no significant difference" in text  # 0.1 > 0.05

    # Limited to a problem that has no runs: nothing to plot.
    with pytest.raises(ValueError):
        oe.export_results(a, output_dir=str(out), problems=["f3"],
                          archivist_address=server.archivist_addr)
    only = oe.export_results({a: ["ecdf"]}, output_dir=str(tmp_path / "one"),
                             problems=[SPHERE],
                             archivist_address=server.archivist_addr)
    assert [os.path.basename(p) for p in only] == [f"{a}.png"]

    with pytest.raises(ValueError):   # a test needs two sessions
        oe.export_results({a: ["mann-whitney"]}, output_dir=str(out),
                          archivist_address=server.archivist_addr)
    with pytest.raises(ValueError):
        oe.export_results({a: ["histogram"]}, output_dir=str(out),
                          archivist_address=server.archivist_addr)
