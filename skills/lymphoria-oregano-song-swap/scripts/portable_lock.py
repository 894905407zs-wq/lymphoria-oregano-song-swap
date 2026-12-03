"""Non-blocking OS file locks, released automatically when a process exits.

Keep the lock file in place after releasing it: unlinking it can let two processes
lock different file objects under the same pathname. Locks protect local tasks;
they are not a distributed lock for machines sharing a network filesystem.
"""
from __future__ import annotations

from contextlib import contextmanager
import errno
import os
from pathlib import Path


_IS_WINDOWS = os.name == "nt"
_BUSY_ERRNOS = {errno.EACCES, errno.EAGAIN, errno.EDEADLK}


class LockBusyError(RuntimeError):
    """Another open handle or process currently owns the lock."""


def _lock(handle):
    if _IS_WINDOWS:
        import msvcrt
        # CRT permits locking past EOF. Do not read/write a sentinel byte before
        # acquiring the lock: another process may already own that byte range.
        # https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/locking
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(handle):
    if _IS_WINDOWS:
        import msvcrt
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def exclusive_file_lock(path: Path):
    """Acquire immediately or raise LockBusyError; never delete/rewrite a lock file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "r+b", buffering=0) as handle:
        try:
            _lock(handle)
        except OSError as exc:
            if exc.errno in _BUSY_ERRNOS:
                raise LockBusyError(f"Another process owns {path.name}; resume after it exits") from exc
            raise
        try:
            yield
        finally:
            _unlock(handle)
