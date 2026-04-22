import json
import zmq
import struct
import math
import warnings
import multiprocessing


class BoundsPenalty:
    """Base class for handling out-of-bounds penalties."""
    def __call__(self, vector) -> float:
        raise NotImplementedError("Subclasses must implement __call__")


class FlatPenalty(BoundsPenalty):
    """Applies a constant flat penalty when a vector is out of bounds."""
    def __init__(self, penalty_value: float = 1e10):
        self.penalty_value = penalty_value

    def __call__(self, vector) -> float:
        return float(self.penalty_value)


class QuadraticPenalty(BoundsPenalty):
    """
    Applies a penalty that scales quadratically with the vector's magnitude.
    Useful for giving the optimizer an approximate gradient back towards the origin/bounds.
    """
    def __init__(self, penalty_factor: float = 1e6, center_offset: float = 0.0):
        self.penalty_factor = penalty_factor
        self.center_offset = center_offset

    def __call__(self, vector) -> float:
        # Simplistic quadratic penalty based on distance from the assumed center
        distance_sq = sum((x - self.center_offset) ** 2 for x in vector)
        return float(self.penalty_factor * distance_sq)


class EvalClient:
    def __init__(self, port: int, penalty_handler: BoundsPenalty = None):
        self.port = port
        self.context = None
        self.sock = None
        self.penalty_handler = penalty_handler or FlatPenalty()

    def __enter__(self):
        self.context = zmq.Context()
        self.sock = self.context.socket(zmq.REQ)
        self.sock.connect(f"tcp://localhost:{self.port}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.sock:
            self.sock.close()
        if self.context:
            self.context.term()

    def evaluate(self, vector) -> float:
        if hasattr(vector, 'tolist'):
            vector = vector.tolist()
        pack_format = f'{len(vector)}d'
        message_bytes = struct.pack(pack_format, *vector)
        self.sock.send(message_bytes)

        reply_bytes = self.sock.recv()
        status, value = struct.unpack('<Bd', reply_bytes)

        if status == 1 << 4:
            raise ValueError("Dimension mismatch")
        elif status == 1 << 5:
            # Vector evaluated outside bounds
            return self.penalty_handler(vector)
        return value

    def __call__(self, vector):
        return self.evaluate(vector)


def _run_single_experiment(plugin_id, optimizer_func, eval_id, penalty_handler, *args, **kwargs):
    context = zmq.Context()
    manager_socket = context.socket(zmq.REQ)
    manager_socket.connect("tcp://localhost:5000")

    manager_socket.send_string(plugin_id, flags=zmq.SNDMORE)
    manager_socket.send_string(eval_id)
    
    port_str = manager_socket.recv_string()
    port = int(port_str)

    manager_socket.close()
    context.term()

    with EvalClient(port, penalty_handler) as client:
        return optimizer_func(client, *args, **kwargs)


def _run_single_wrapper(payload):
    plugin_id, optimizer_func, eval_id, penalty_handler, args, kwargs = payload
    return _run_single_experiment(plugin_id, optimizer_func, eval_id, penalty_handler, *args, **kwargs)


def run_suite(plugin_ids: list[str], optimizer_func, *args, eval_id: str, penalty_handler: BoundsPenalty = None, **kwargs):
    """
    Run an optimization algorithm across multiple test plugins in parallel.
    Behind the scenes, we coordinate the connection and create the bound objective function.
    """
    results = {}
    if penalty_handler is None:
        penalty_handler = FlatPenalty()
        
    payloads = [(pid, optimizer_func, eval_id, penalty_handler, args, kwargs) for pid in plugin_ids]
    
    with multiprocessing.Pool(processes=len(plugin_ids)) as pool:
        res_list = pool.map(_run_single_wrapper, payloads)
        for pid, res in zip(plugin_ids, res_list):
            results[pid] = res
    return results


def plot_results(eval_id: str, plugin_id: str = None):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required for plot_results")
        return
        
    context = zmq.Context()
    sock = context.socket(zmq.REQ)
    sock.connect("tcp://localhost:5000")

    sock.send_string("REQUEST_PLOT_DATA", flags=zmq.SNDMORE)
    
    if plugin_id:
        sock.send_string(eval_id, flags=zmq.SNDMORE)
        sock.send_string(plugin_id)
    else:
        sock.send_string(eval_id)

    reply = sock.recv_string()
    sock.close()
    context.term()

    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        print("Failed to decode server response:", reply)
        return

    if not data:
        print("No data returned or session not found.")
        return

    num_plugins = len(data)
    fig, axes = plt.subplots(num_plugins, 2, figsize=(12, 4 * num_plugins), squeeze=False)
    fig.suptitle(f"Results for session: {eval_id}", fontsize=16)

    for i, (plugin, pdata) in enumerate(data.items()):
        conv_ax = axes[i, 0]
        ecdf_ax = axes[i, 1]

        points = pdata.get("points", [])
        points_x = pdata.get("points_x", [])
        if points:
            if points_x and len(points_x) == len(points):
                conv_ax.plot(points_x, points, label=plugin)
            else:
                conv_ax.plot(range(len(points)), points, label=plugin)
            conv_ax.set_title(f"{plugin} - Convergence")
            conv_ax.set_yscale("log")
            conv_ax.set_xlabel("Evaluations")
        conv_ax.legend()
        conv_ax.grid(True)

        ecdf_x = pdata.get("ecdf_x", [])
        ecdf_y = pdata.get("ecdf_y", [])
        if ecdf_x and ecdf_y:
            ecdf_ax.plot(ecdf_x, ecdf_y, drawstyle='steps-post', color='orange')
            ecdf_ax.set_title(f"{plugin} - ECDF")
            ecdf_ax.set_xlabel("Evaluations")
            ecdf_ax.set_xscale("log")
            ecdf_ax.set_ylim(0, 1.1)
            ecdf_ax.set_ylabel("Proportion of targets reached")
            ecdf_ax.grid(True)

    plt.tight_layout()
    plt.savefig("results.png")
    print(f"Plot saved to results.png")
