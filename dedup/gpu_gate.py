"""Optional cooperative GPU sharing with other jobs on the same machine (file locks, FIFO queue, time slices)."""
from __future__ import annotations

import fcntl
import os
import time

import json
from pathlib import Path


def _config() -> dict:
    """Optional gpu_share.local.json next to the package (not tracked):
    {"lock": ".../gpu.lock", "queue": ".../gpu.queue", "flocks": ["...", "..."], "hold": ".../gpu.hold-me"}.
    Without it the GPU is used without any coordination."""
    p = Path(__file__).resolve().parents[1] / "gpu_share.local.json"
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return {}


_CFG = _config()
LOCK = _CFG.get("lock", "")
QUEUE = _CFG.get("queue", "")
FLOCKS = tuple(_CFG.get("flocks", []))


def _flock_held(path: str) -> bool:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


def busy() -> bool:
    if not LOCK:
        return False
    if os.path.exists(LOCK):
        return True
    try:
        if os.listdir(QUEUE):
            return True
    except OSError:
        pass
    return any(_flock_held(p) for p in FLOCKS)


def wait_free(poll: float = 0.5, verbose: bool = False) -> float:
    """Block while another session wants the GPU. Returns seconds waited."""
    if not busy():
        return 0.0
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    t = time.time()
    while busy():
        time.sleep(poll)
    if verbose:
        print(f"[gpu_gate] paused {time.time() - t:.1f}s", flush=True)
    return time.time() - t


# ---- time slices -------------------------------------------------------------------------------------
# With a shared-GPU config, long jobs hold the GPU in slices of at most SLICE_S seconds, taken in the lock order
# the other users expect (wait for no lock file -> flocks -> FIFO ticket -> lock file), then release and queue again.
HOLD = _CFG.get("hold", "")
SLICE_S = float(_CFG.get("slice_seconds", 30.0))
YIELD_S = 1.5


class Slice:
    """acquire() blocks until we own the GPU; release() hands it back. Same lock order as gg.sh:
    wait for no gpu.lock -> flock perf5 -> flock tas-perf -> FIFO ticket -> noclobber gpu.lock."""

    def __init__(self):
        self.fds = []
        self.held = False
        self.t = 0.0
        self.waited = 0.0
        self.enabled = bool(LOCK) and os.path.isdir(os.path.dirname(LOCK))
        self.released_at = 0.0

    @staticmethod
    def _alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def _clear_stale(self):
        """Remove gpu.lock when the process that wrote it is gone (same rule as gpu.sh)."""
        try:
            txt = open(LOCK).read()
            lp = int(txt.split("pid=")[1].split()[0]) if "pid=" in txt else None
            if lp is not None and not self._alive(lp):
                os.remove(LOCK)
        except (OSError, ValueError, IndexError):
            pass

    def _install_handlers(self):
        if getattr(self, "_handlers", False):
            return
        import atexit, signal
        atexit.register(self.release)
        def bye(signum, frame):
            self.release()
            raise SystemExit(128 + signum)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            try:
                signal.signal(sig, bye)
            except (ValueError, OSError):
                pass
        self._handlers = True

    def acquire(self):
        t = time.time()
        self._install_handlers()
        if self.enabled:
            # Waiters in gpurun.sh poll for a missing gpu.lock once a second and leave no ticket while they do,
            # so re-taking the lock right after a release would starve them: stay out for YIELD_S first.
            gap = YIELD_S - (time.time() - self.released_at)
            if gap > 0:
                time.sleep(gap)
            while HOLD and os.path.exists(HOLD):
                time.sleep(2)
            while os.path.exists(LOCK):
                self._clear_stale()
                time.sleep(0.1)
            for p in FLOCKS:
                os.makedirs(os.path.dirname(p), exist_ok=True)
                fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o644)
                fcntl.flock(fd, fcntl.LOCK_EX)
                self.fds.append(fd)
            os.makedirs(QUEUE, exist_ok=True)
            pid = os.getpid()
            ticket = os.path.join(QUEUE, f"{time.time_ns()}-{pid}-anime-dedup")
            open(ticket, "w").close()
            try:
                while True:
                    names = sorted(os.listdir(QUEUE))
                    for nm in names:
                        try:
                            if not self._alive(int(nm.split("-")[1])):
                                os.remove(os.path.join(QUEUE, nm))
                        except (ValueError, IndexError, OSError):
                            pass
                    names = sorted(os.listdir(QUEUE))
                    if names and os.path.join(QUEUE, names[0]) == ticket:
                        try:
                            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                            os.write(fd, f"anime-dedup-{pid} pid={pid} {int(time.time())} {time.strftime('%H:%M:%S')}\n".encode())
                            os.close(fd)
                            break
                        except FileExistsError:
                            try:
                                txt = open(LOCK).read()
                                lp = int(txt.split("pid=")[1].split()[0]) if "pid=" in txt else None
                                if lp is not None and not self._alive(lp):
                                    os.remove(LOCK)
                                    continue
                            except (OSError, ValueError, IndexError):
                                pass
                    time.sleep(0.1)
            finally:
                try:
                    os.remove(ticket)
                except OSError:
                    pass
            self.held = True
        self.t = time.time()
        self.waited += self.t - t

    def expired(self) -> bool:
        return self.enabled and time.time() - self.t >= SLICE_S

    def release(self):
        if self.held:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception:
                pass
            try:
                os.remove(LOCK)
            except OSError:
                pass
            self.held = False
            self.released_at = time.time()
        for fd in reversed(self.fds):
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
        self.fds = []
