"""Offline OS-lock tests plus Windows-branch tests without importing fcntl."""
from __future__ import annotations

import builtins
import errno
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import portable_lock


SCRIPTS = Path(__file__).resolve().parent


class PortableLockTests(unittest.TestCase):
    def test_excludes_other_process_and_does_not_remove_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "task.lock"
            code = """import sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from portable_lock import exclusive_file_lock, LockBusyError
try:
    with exclusive_file_lock(Path(sys.argv[2])):
        pass
except LockBusyError:
    raise SystemExit(64)
"""
            with portable_lock.exclusive_file_lock(path):
                child = subprocess.run([sys.executable, "-c", code, str(SCRIPTS), str(path)],
                                       capture_output=True, text=True, timeout=10)
                self.assertEqual(child.returncode, 64, child.stderr)
            self.assertTrue(path.exists())
            child = subprocess.run([sys.executable, "-c", code, str(SCRIPTS), str(path)],
                                   capture_output=True, text=True, timeout=10)
            self.assertEqual(child.returncode, 0, child.stderr)

    def test_exception_and_abrupt_exit_release_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "task.lock"
            with self.assertRaisesRegex(ValueError, "fixture"):
                with portable_lock.exclusive_file_lock(path):
                    raise ValueError("fixture")
            code = """import os, sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from portable_lock import exclusive_file_lock
with exclusive_file_lock(Path(sys.argv[2])):
    os._exit(17)
"""
            child = subprocess.run([sys.executable, "-c", code, str(SCRIPTS), str(path)],
                                   capture_output=True, text=True, timeout=10)
            self.assertEqual(child.returncode, 17, child.stderr)
            with portable_lock.exclusive_file_lock(path):
                pass

    def test_existing_contents_are_not_modified(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "task.lock"
            path.write_bytes(b"prior diagnostic text")
            with portable_lock.exclusive_file_lock(path):
                pass
            self.assertEqual(path.read_bytes(), b"prior diagnostic text")

    def test_windows_uses_nonblocking_byte_lock_without_fcntl_or_sentinel(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "task.lock"
            fake = SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=Mock())
            original_import = builtins.__import__

            def windows_import(name, *args, **kwargs):
                if name == "fcntl":
                    raise ImportError("fcntl is unavailable on Windows")
                return original_import(name, *args, **kwargs)

            with patch.object(portable_lock, "_IS_WINDOWS", True), patch.dict(sys.modules, {"msvcrt": fake}), \
                    patch("builtins.__import__", side_effect=windows_import):
                with portable_lock.exclusive_file_lock(path):
                    self.assertEqual(path.stat().st_size, 0)
            self.assertEqual([call.args[1:] for call in fake.locking.call_args_list], [(2, 1), (0, 1)])

    def test_windows_contention_is_reported_and_no_unlock_is_attempted(self):
        with tempfile.TemporaryDirectory() as temporary:
            fake = SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0,
                                   locking=Mock(side_effect=OSError(errno.EACCES, "locked")))
            with patch.object(portable_lock, "_IS_WINDOWS", True), patch.dict(sys.modules, {"msvcrt": fake}):
                with self.assertRaises(portable_lock.LockBusyError):
                    with portable_lock.exclusive_file_lock(Path(temporary) / "task.lock"):
                        self.fail("must not acquire")
            self.assertEqual(fake.locking.call_count, 1)

    def test_other_os_errors_are_not_misreported_as_contention(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(portable_lock, "_lock", side_effect=OSError(errno.EBADF, "bad fd")):
                with self.assertRaises(OSError) as error:
                    with portable_lock.exclusive_file_lock(Path(temporary) / "task.lock"):
                        self.fail("must not acquire")
            self.assertEqual(error.exception.errno, errno.EBADF)


if __name__ == "__main__":
    unittest.main(verbosity=2)
