"""Large duplicate scans must fail closed and leave no owned scratch on kill."""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
from pathlib import Path

import pytest

@pytest.mark.skipif(sys.platform != "linux" or not Path("/proc/self/fd").is_dir(),
                    reason="uses procfs to prove the database spilled before SIGKILL")
def test_sqlite_spill_is_reclaimed_if_killed_mid_insert(tmp_path):
    # Pausing inside the entries iterator leaves the writer and its database
    # live, without racing a wall-clock estimate of how long spilling takes.
    code = """
import sys
from kinema.checks.duplicates import _shared_owners

def entries():
    for i in range(3000):
        yield i.to_bytes(8, 'big') + bytes(4088), i, 0
    print('inserting', flush=True)
    sys.stdin.read(1)
    raise AssertionError('expected SIGKILL')

list(_shared_owners(entries(), spill=True))
"""
    env = dict(os.environ, TMPDIR=str(tmp_path), SQLITE_TMPDIR=str(tmp_path))
    with subprocess.Popen([sys.executable, "-c", code], env=env, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as child:
        try:
            # stdout stays open at the insertion barrier, so use select for
            # a bounded wait rather than communicate (which would close stdin).
            assert child.stdout is not None
            ready, _, _ = select.select([child.stdout], [], [], 20)
            assert ready, "subprocess did not reach the insertion barrier"
            line = child.stdout.readline()
            if not line and child.stderr is not None:
                pytest.fail(child.stderr.read())
            assert line.strip() == "inserting"
            scratch = [fd for fd in Path(f"/proc/{child.pid}/fd").iterdir()
                       if os.readlink(fd).startswith(f"{tmp_path}/")]
            assert any(fd.stat().st_size > 1024 * 1024 for fd in scratch), "did not spill to disk"
        finally:
            child.kill()
            child.wait(timeout=10)
        assert child.returncode == -signal.SIGKILL
    assert list(tmp_path.iterdir()) == []
