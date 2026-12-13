"""Node processes running `sim/worker.mjs`, spoken to over JSON lines.

Wire protocol (one JSON object per line each way):

    -> {"op": "validate", "format": "gen9ou", "teams": [export_text, ...]}
    <- {"results": [{"packed": str | null, "errors": [str]}]}

    -> {"op": "advance",
        "start": [{"id", "format", "seed", "p1", "p2", "features", "keepLog",
                   "belief": {"p1": bool, "p2": bool}}],
        "step":  [{"id", "choices": {"p1": "move 1", "p2": "switch 3"}}]}
    <- {"results": [{"id", "decisions": [{"side", "obs", "features"?}], "ended",
                     "winner"?, "turns"?, "log"?}], "host_ms"}

       With "encode": {"p1": id} (a layout registered by the "encoder" op), that side's
       decisions are {"side", "enc": base64 of the encoded arrays, "potential"} (sim/src/encode.mjs).
    -> {"op": "encoder", "id": str, "spec": StateEncoder.worker_spec()}
    <- {"result": id}

    -> {"op": "stats", "teams": [packed, ...]}      real stats of each set (for evaluation)
    <- {"results": [{species: {"hp", "atk", "def", "spa", "spd", "spe"}}]}
    -> {"op": "convert", "replays": [{"id", "log"}], "features": bool, "belief": bool}
    <- {"results": [{"id", "ok", "error"?, "winner", "turns", "stats",
                     "sides": {"p1": {"won", "team", "steps": [{"kind", "turn", "obs", "features"?, "action"}]}}}]}
       Replay logs -> one trajectory per player (sim/src/replay.mjs).

    -> {"op": "dex", "gen": 9, "species": [name, ...], "moves": [name, ...]}
    <- {"result": {"species": {name: {name, baseSpecies, types, baseStats} | {exists: false}},
                   "moves": {name: {name, category, type} | {exists: false}}}}

    <- {"error": {"kind", "message"}}   on any failure; the worker stays usable.

One message serves many battles, so the per-message cost is shared.
"""
from __future__ import annotations

import json
import queue
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

SIM_DIR = Path(__file__).resolve().parents[3] / "sim"
DEFAULT_TIMEOUT_S = 120.0


class SimError(RuntimeError):
    """The simulator rejected a request. `kind` is stable and matchable (e.g. "invalid_choice")."""

    def __init__(self, kind: str, message: str):
        super().__init__(f"[{kind}] {message}")
        self.kind = kind
        self.message = message

    def __reduce__(self):
        # The default pickles only the formatted text, which __init__ can't take back, so an
        # error from an actor process would break the pool and hide what went wrong.
        return type(self), (self.kind, self.message)


def _parse(line: str) -> dict[str, Any]:
    reply = json.loads(line)
    if "error" in reply:
        err = reply["error"]
        detail = err.get("message", "") + ("\n" + err["stack"] if err.get("stack") else "")
        raise SimError(err.get("kind", "internal"), detail)
    return reply


class SimWorker:
    """One Node process. Replies are delivered as (tag, line) to `replies`, which a pool
    may share between workers so it can wait on whichever answers first."""

    def __init__(self, sim_dir: Path = SIM_DIR, node: str | None = None,
                 replies: "queue.Queue[tuple[int, str]] | None" = None, tag: int = 0):
        node = node or shutil.which("node")
        if node is None:
            raise SimError("no_node", "Node.js is not on PATH")
        if not (sim_dir / "node_modules" / "@pkmn" / "sim").exists():
            raise SimError("not_installed", f"run `npm install` in {sim_dir}")
        self.tag = tag
        self.encoders: set[str] = set()  # state-encoder layouts registered in this process
        self._replies = replies if replies is not None else queue.Queue()
        self._stderr = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        self._proc = subprocess.Popen(
            [node, str(sim_dir / "worker.mjs")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        # A reader thread lets callers wait with a deadline instead of blocking forever.
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            self._replies.put((self.tag, line))
        self._replies.put((self.tag, ""))  # EOF marker

    def send(self, msg: dict[str, Any]) -> None:
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(json.dumps(msg, separators=(",", ":")) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise SimError("worker_died", f"writing to sim worker: {e}; stderr: {self.stderr_tail()}") from e

    def recv(self, timeout_s: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
        """Next reply; only valid when this worker does not share its reply queue."""
        try:
            tag, line = self._replies.get(timeout=timeout_s)
        except queue.Empty:
            raise SimError("timeout", f"sim worker sent nothing for {timeout_s}s") from None
        assert tag == self.tag, "recv() on a worker whose replies are pooled"
        return self.decode(line)

    def decode(self, line: str) -> dict[str, Any]:
        if not line:
            raise SimError("worker_died", f"sim worker exited{self._exit_info()}; stderr: {self.stderr_tail()}")
        try:
            return _parse(line)
        except json.JSONDecodeError as e:
            # A cut-off reply line: the worker died while its reply was still being written
            # (a reply line can only end without "\n" at EOF). Say why, not just "bad JSON".
            raise SimError("worker_died", f"sim worker sent a cut-off reply ({len(line)} chars, {e}){self._exit_info()}; "
                                          f"stderr: {self.stderr_tail()}") from e

    def _exit_info(self) -> str:
        try:
            code = self._proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            return " (process still running)"
        return f" (exit code {code}, 0x{code & 0xFFFFFFFF:08X})" if code is not None else ""

    def request(self, msg: dict[str, Any], timeout_s: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
        self.send(msg)
        return self.recv(timeout_s)

    def validate(self, fmt: str, teams: list[str]) -> list[dict[str, Any]]:
        return self.request({"op": "validate", "format": fmt, "teams": teams})["results"]

    def dex(self, species: list[str] = (), moves: list[str] = (), gen: int = 9) -> dict[str, Any]:
        return self.request({"op": "dex", "gen": gen, "species": list(species), "moves": list(moves)})["result"]

    def stderr_tail(self, n: int = 4000) -> str:
        self._stderr.seek(0)
        return self._stderr.read()[-n:]

    def close(self) -> None:
        if self._proc.poll() is None:
            assert self._proc.stdin is not None
            try:
                self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self._proc.kill()
                self._proc.wait(timeout=5)
        self._stderr.close()

    def __enter__(self) -> "SimWorker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class WorkerPool:
    """N workers whose replies arrive on one queue, so the caller can serve whichever
    worker is ready instead of waiting for the slowest each round."""

    def __init__(self, n: int, **kwargs: Any):
        assert n >= 1, n
        self._replies: queue.Queue[tuple[int, str]] = queue.Queue()
        self.workers: list[SimWorker] = []
        try:
            for i in range(n):
                self.workers.append(SimWorker(replies=self._replies, tag=i, **kwargs))
        except BaseException:
            self.close()
            raise

    def __len__(self) -> int:
        return len(self.workers)

    def send(self, i: int, msg: dict[str, Any]) -> None:
        self.workers[i].send(msg)

    def recv_any(self, timeout_s: float = DEFAULT_TIMEOUT_S) -> tuple[int, dict[str, Any]]:
        try:
            i, line = self._replies.get(timeout=timeout_s)
        except queue.Empty:
            raise SimError("timeout", f"no sim worker replied for {timeout_s}s") from None
        return i, self.workers[i].decode(line)

    def recv_ready(self) -> list[tuple[int, dict[str, Any]]]:
        """Every reply that has already arrived, without waiting."""
        out = []
        while True:
            try:
                i, line = self._replies.get_nowait()
            except queue.Empty:
                return out
            out.append((i, self.workers[i].decode(line)))

    def register_encoder(self, enc_id: str, spec: dict[str, Any]) -> None:
        """Make a state-encoder layout known to every worker (once per worker process).
        Must not overlap with other traffic on the pool."""
        for i, w in enumerate(self.workers):
            if enc_id in w.encoders:
                continue
            self.send(i, {"op": "encoder", "id": enc_id, "spec": spec})
            j, _ = self.recv_any()
            assert j == i, (j, i)
            w.encoders.add(enc_id)

    def validate(self, fmt: str, teams: list[str]) -> list[dict[str, Any]]:
        """Must not overlap with other traffic on the pool."""
        self.send(0, {"op": "validate", "format": fmt, "teams": teams})
        i, reply = self.recv_any()
        assert i == 0, i
        return reply["results"]

    def dex(self, species: list[str] = (), moves: list[str] = (), gen: int = 9) -> dict[str, Any]:
        """Must not overlap with other traffic on the pool."""
        self.send(0, {"op": "dex", "gen": gen, "species": list(species), "moves": list(moves)})
        i, reply = self.recv_any()
        assert i == 0, i
        return reply["result"]

    def close(self) -> None:
        for w in self.workers:
            w.close()

    def __enter__(self) -> "WorkerPool":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
