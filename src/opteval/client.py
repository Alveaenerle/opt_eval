import zmq
import struct
import math
import warnings
import multiprocessing


class EvalClient:
    def __init__(self, port: int):
        self.port = port
        self.context = None
        self.sock = None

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
            warnings.warn("Outside bounds")
            return 1e10
        return value

    def __call__(self, vector):
        return self.evaluate(vector)


def _run_single_experiment(plugin_id, optimizer_func, *args, **kwargs):
    context = zmq.Context()
    manager_socket = context.socket(zmq.REQ)
    manager_socket.connect("tcp://localhost:5000")

    manager_socket.send_string(plugin_id)
    port_str = manager_socket.recv_string()
    port = int(port_str)

    manager_socket.close()
    context.term()

    with EvalClient(port) as client:
        return optimizer_func(client, *args, **kwargs)


def _run_single_wrapper(payload):
    plugin_id, optimizer_func, args, kwargs = payload
    return _run_single_experiment(plugin_id, optimizer_func, *args, **kwargs)


def run_suite(plugin_ids: list[str], optimizer_func, *args, **kwargs):
    """
    Run an optimization algorithm across multiple test plugins in parallel.
    Behind the scenes, we coordinate the connection and create the bound objective function.
    """
    results = {}
    payloads = [(pid, optimizer_func, args, kwargs) for pid in plugin_ids]
    with multiprocessing.Pool(processes=len(plugin_ids)) as pool:
        res_list = pool.map(_run_single_wrapper, payloads)
        for pid, res in zip(plugin_ids, res_list):
            results[pid] = res
    return results
