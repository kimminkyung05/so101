"""Observation/action link between the simulator process and a model process.

Only the standard library and numpy, Python >= 3.10, so every model environment can import this file as it is.
Wire format (TCP): 4-byte big-endian header length, JSON header, then the raw bytes of each array listed in
header["arrays"] = [[name, dtype, shape], ...]. No pickle: a message can never execute code.

request -> reply (every request gets exactly one reply)
  hello                                    -> hello  {protocol, name, checkpoint, settings}
  reset                                    -> ok     (new episode: drop all history)
  predict {instruction} + image.<camera> uint8 HxWx3 RGB, state float64 (6,) rad
                                           -> action {model_s: seconds in the model} + action float (n, 6): absolute joint targets in rad, n >= 1.
                                              The client executes all n at control_hz, then asks again.
  anything that raises in the model        -> error  {message}; the server stays up for the next request
"""
from __future__ import annotations

import json
import socket
import struct
import time
import traceback

import numpy as np

PROTOCOL = 1
MAX_HEADER, MAX_ARRAY = 1 << 20, 1 << 28


class PolicyError(RuntimeError):
    """The model side did not deliver an action."""


class InfrastructureError(PolicyError):
    """Server unreachable or connection lost: nothing is known about the model, so the run stops and is not scored."""


class ModelError(PolicyError):
    """The model raised or answered with an unusable action: the episode counts as a failure (`model_error`)."""


def send(sock: socket.socket, header: dict, arrays: dict | None = None) -> None:
    arrays = {k: np.ascontiguousarray(v) for k, v in (arrays or {}).items()}
    raw = json.dumps({**header, "arrays": [[k, v.dtype.str, v.shape] for k, v in arrays.items()]}).encode()
    sock.sendall(struct.pack(">I", len(raw)) + raw + b"".join(v.tobytes() for v in arrays.values()))


def _read(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        part = sock.recv(min(n - len(buf), 1 << 20))
        if not part:
            raise ConnectionError("connection closed")
        buf += part
    return bytes(buf)


def receive(sock: socket.socket) -> tuple[dict, dict]:
    size = struct.unpack(">I", _read(sock, 4))[0]
    if size > MAX_HEADER:
        raise ValueError("header too large")
    header, arrays = json.loads(_read(sock, size)), {}
    for name, dtype, shape in header.pop("arrays"):
        dt = np.dtype(dtype)
        count = int(np.prod(shape, dtype=np.int64))
        if dt.kind not in "fiu" or min(shape, default=0) < 0 or count * dt.itemsize > MAX_ARRAY:
            raise ValueError(f"bad array {name} {dtype} {shape}")
        arrays[name] = np.frombuffer(_read(sock, count * dt.itemsize), dt).reshape(shape)
    return header, arrays


def serve(model, port: int, host: str = "127.0.0.1") -> None:
    """Run in the model process. `model` has name, checkpoint, settings (dict), reset(), and
    predict(images: dict, state, instruction) -> (n, 6). One client at a time.
    There is no authentication: keep the default host and reach a remote GPU through an SSH tunnel."""
    with socket.create_server((host, port)) as listener:
        print(f"{model.name} ready on {host}:{listener.getsockname()[1]}", flush=True)
        while True:
            conn, _ = listener.accept()
            with conn:
                try:
                    while True:
                        header, arrays = receive(conn)
                        try:
                            send(conn, *_answer(model, header, arrays))
                        except (ConnectionError, TimeoutError):
                            raise
                        except Exception as e:
                            traceback.print_exc()
                            send(conn, {"type": "error", "message": f"{type(e).__name__}: {e}"[:2000]})
                except (OSError, ValueError, KeyError, struct.error) as e:
                    print(f"client gone: {e}", flush=True)


def _answer(model, header, arrays):
    kind = header["type"]
    if kind == "hello":
        return {"type": "hello", "protocol": PROTOCOL, "name": model.name, "checkpoint": model.checkpoint,
                "settings": model.settings}, {}
    if kind == "reset":
        model.reset()
        return {"type": "ok"}, {}
    if kind == "predict":
        images = {k[6:]: v for k, v in arrays.items() if k.startswith("image.")}
        t0 = time.perf_counter()
        action = np.atleast_2d(np.asarray(model.predict(images, arrays["state"], header["instruction"]), float))
        return {"type": "action", "model_s": time.perf_counter() - t0}, {"action": action}
    raise ValueError(f"unknown request {kind!r}")


class RemotePolicy:
    """Simulator-side client with the same interface as a local policy."""
    privileged = False

    def __init__(self, address: str, timeout: float = 120.0):
        host, port = address.rsplit(":", 1)
        try:
            self._sock = socket.create_connection((host, int(port)), timeout=timeout)
        except OSError as e:
            raise InfrastructureError(f"no model server at {address}: {e}") from e
        hello, _ = self._ask({"type": "hello"})
        if hello.get("protocol") != PROTOCOL:
            raise InfrastructureError(f"protocol {hello.get('protocol')} != {PROTOCOL}")
        self.name, self.checkpoint, self.settings = hello["name"], hello["checkpoint"], hello["settings"]
        self._queue, self.inference, self._steps = [], [], 0

    def _ask(self, header, arrays=None):
        try:
            send(self._sock, header, arrays)
            reply, out = receive(self._sock)
        except (OSError, ValueError) as e:
            raise InfrastructureError(f"model server link failed: {e}") from e
        if reply["type"] == "error":
            raise ModelError(reply["message"])
        return reply, out

    def reset(self):
        self._queue, self.inference, self._steps = [], [], 0          # inference: one entry per request, none for queued steps
        self._ask({"type": "reset"})

    def predict(self, observation, instruction):
        if not self._queue:
            arrays = {f"image.{k}": v for k, v in observation["images"].items()}
            t0 = time.perf_counter()
            reply, out = self._ask({"type": "predict", "instruction": instruction}, {**arrays, "state": observation["state"]})
            self.inference.append({"step": self._steps, "round_trip_s": round(time.perf_counter() - t0, 5), "model_s": reply.get("model_s")})
            action = out.get("action")
            if action is None or action.ndim != 2 or action.shape[1] != 6 or not len(action):
                raise ModelError(f"action must have shape (n, 6), got {None if action is None else action.shape}")
            self._queue = list(action)
        self._steps += 1
        return self._queue.pop(0)

    def close(self):
        self._sock.close()
