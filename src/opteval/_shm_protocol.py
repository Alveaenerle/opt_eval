"""POSIX-shm wire format for the SHM-transport Evaluator.

Mirrors src/evaluator/shm_protocol.hpp on the server side. Layout, sizes, and
field order must stay in lock-step with that header.

We treat std::atomic<uint32_t> on the C++ side as plain c_uint32 here: on x86_64
with the system memory model (TSO), aligned 32-bit loads and stores are atomic
and have acquire/release ordering implicitly. That matches what the C++ side
uses (std::memory_order_acquire/release / seq_cst, which on x86 compile to plain
mov instructions for non-RMW ops).
"""

from __future__ import annotations

import ctypes

MAX_DIM = 4096
PLUGIN_ID_LEN = 256
EVAL_ID_LEN = 256
SESSION_NAME_LEN = 96
ERROR_LEN = 256


class ConnectRegion(ctypes.Structure):
    _fields_ = [
        ("client_request", ctypes.c_uint32),
        ("server_ack", ctypes.c_uint32),
        ("session_status", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("plugin_id", ctypes.c_char * PLUGIN_ID_LEN),
        ("eval_id", ctypes.c_char * EVAL_ID_LEN),
        ("session_name", ctypes.c_char * SESSION_NAME_LEN),
        ("session_error", ctypes.c_char * ERROR_LEN),
    ]


class SessionRegion(ctypes.Structure):
    _fields_ = [
        ("request_ready", ctypes.c_uint32),   # client -> server
        ("response_ready", ctypes.c_uint32),  # server -> client
        ("shutdown", ctypes.c_uint32),        # client -> server: close session
        ("closed_ack", ctypes.c_uint32),      # server -> client: log flushed
        ("dim", ctypes.c_uint32),             # request: # doubles in values
        ("want_gradient", ctypes.c_uint32),   # request: 1 = also return gradient
        ("status", ctypes.c_uint32),          # response: status bitmask
        ("has_gradient", ctypes.c_uint32),    # response: 1 = gradient filled
        ("value", ctypes.c_double),
        ("values", ctypes.c_double * MAX_DIM),
        ("violation", ctypes.c_double * MAX_DIM),
        ("gradient", ctypes.c_double * MAX_DIM),
    ]


CONNECT_SIZE = ctypes.sizeof(ConnectRegion)
SESSION_SIZE = ctypes.sizeof(SessionRegion)
