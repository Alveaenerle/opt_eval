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
PROBLEM_ID_LEN = 256
PLUGIN_NAME_LEN = 256
EVAL_ID_LEN = 256
SESSION_NAME_LEN = 96
ERROR_LEN = 256
INFO_NAME_LEN = 128
INFO_DESCRIPTION_LEN = 512

# SessionRegion.info_flags bits.
INFO_HAS_BOUNDS = 1 << 0
INFO_HAS_GRADIENT = 1 << 1
INFO_HAS_OPTIMUM = 1 << 2

# ConnectRegion.session_status values.
SESSION_OK = 0
SESSION_ERROR = 1
SESSION_LIMIT = 2


class ConnectRegion(ctypes.Structure):
    _fields_ = [
        ("client_request", ctypes.c_uint32),
        ("server_ack", ctypes.c_uint32),
        ("session_status", ctypes.c_uint32),
        ("has_seed", ctypes.c_uint32),         # request: 1 = seed is set
        ("run_index", ctypes.c_int64),         # request: run number, -1 = auto
        ("seed", ctypes.c_int64),              # request: the run's RNG seed
        ("problem_id", ctypes.c_char * PROBLEM_ID_LEN),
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
        ("close_status", ctypes.c_uint32),    # with closed_ack: 0 = run complete
        ("info_dim", ctypes.c_uint32),        # problem description (read-only)
        ("info_flags", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),           # keeps `value` 8-byte aligned
        ("value", ctypes.c_double),
        ("info_min_bound", ctypes.c_double),
        ("info_max_bound", ctypes.c_double),
        ("info_optimum", ctypes.c_double),
        ("info_plugin", ctypes.c_char * PLUGIN_NAME_LEN),
        ("info_name", ctypes.c_char * INFO_NAME_LEN),
        ("info_description", ctypes.c_char * INFO_DESCRIPTION_LEN),
        ("values", ctypes.c_double * MAX_DIM),
        ("violation", ctypes.c_double * MAX_DIM),
        ("gradient", ctypes.c_double * MAX_DIM),
    ]


CONNECT_SIZE = ctypes.sizeof(ConnectRegion)
SESSION_SIZE = ctypes.sizeof(SessionRegion)
