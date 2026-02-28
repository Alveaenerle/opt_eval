import zmq
import struct
import math
import warnings
import socket
import subprocess
import time


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]


class EvalClient:
    def __init__(self, server_executable: str, plugin_path: str):
        self.server_executable = server_executable
        self.plugin_path = plugin_path
        self.port = None
        self.server_process = None

        self.context = None
        self.socket = None

    def __enter__(self):
        self.port = get_free_port()
        print(f"[opt_eval] Assigned port: {self.port}")

        print(f"[opt_eval] Initializing server with: {self.plugin_path}")
        self.server_process = subprocess.Popen([
            self.server_executable,
            str(self.port),
            self.plugin_path
        ])

        time.sleep(0.5)

        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.connect(f"tcp://localhost:{self.port}")
        print("[opt_eval] Connected to server.")

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        print("[opt_eval] Closing client connection...")
        if self.socket:
            self.socket.close()
        if self.context:
            self.context.term()

        if self.server_process:
            print("[opt_eval] Shutting down C++ server...")
            self.server_process.terminate()
            self.server_process.wait()

        print("[opt_eval] Environment safely closed.")

    def evaluate(self, vector: list[float]) -> float:
        pack_format = f'{len(vector)}d'
        message_bytes = struct.pack(pack_format, *vector)
        self.socket.send(message_bytes)

        reply_bytes = self.socket.recv()
        status, value = struct.unpack('<Bd', reply_bytes)

        if status == 1:
            raise ValueError("Dimension mismatch: The provided vector does not match the expected dimensionality of the benchmark function.")
        elif status == 2:
            warnings.warn("Outside bounds: The provided vector is outside the defined bounds of the benchmark function. Returning NaN.")
            return math.nan

        return value
