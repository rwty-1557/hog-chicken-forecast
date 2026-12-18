"""Save completed weeks or batches atomically under an exclusive task lock."""
from contextlib import contextmanager
from datetime import datetime
import csv
import json
import os
from pathlib import Path
import tempfile
import time


# ============================================
# 1. Atomic writes for checkpoints and reports
# ============================================
def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def atomic(path, write, encoding="utf-8"):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Create the temporary file beside the destination so replacement stays
    # on the same filesystem, even if the system temp folder is on another drive.
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        # Publish the completed record only after flushing its contents.
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def save_json(path, value):
    atomic(path, lambda f: json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False))


def save_csv(path, fields, rows):
    def write(f):
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    atomic(path, write, "utf-8-sig")


# ===============================================
# 2. Exclusive access to a row's output directory
# ===============================================
@contextmanager
def task_lock(directory):
    """The OS releases the lock on exit. Keeping the file prevents competing locks on different files."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "task.lock").open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        # The Windows byte-range lock needs a byte to lock, including on first use.
        if not handle.tell():
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another process is running this task. Wait for it to finish.") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


# ===============================================
# 3. Resume completed weeks and inference batches
# ===============================================
class Checkpoints:
    def __init__(self, folder, task_id, progress_step):
        self.folder = folder
        self.task_id = task_id
        self.step = progress_step
        self.computed = self.reused = 0
        self.phase = None
        self.started = time.monotonic()

    @property
    def counts(self):
        return {"computed": self.computed, "reused": self.reused}

    # The callback runs only for a missing phase/key pair. A seed or model
    # branch identifies the phase. A week or batch interval supplies the key.
    def __call__(self, phase, key, compute):
        path = self.folder / phase / (key + ".json")
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            # Check the saved identity before crediting a cache hit.
            if (record.get("task"), record.get("phase"), record.get("key")) != (self.task_id, phase, key):
                raise ValueError(f"Checkpoint identity mismatch: {path}")
            value = record["result"]
            self.reused += 1
        else:
            value = compute()
            save_json(path, {"task": self.task_id, "phase": phase, "key": key, "result": value})
            self.computed += 1
        # Report phase changes immediately and show periodic progress within a phase.
        if self.phase != phase or (self.computed + self.reused) % self.step == 0:
            print(f"  {self.task_id[:5]} | {phase} | {key} | new {self.computed}, cached {self.reused}", flush=True)
        self.phase = phase
        return value
