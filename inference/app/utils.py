# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

from pathlib import Path


def cpu_quota(cgroup: Path = Path("/sys/fs/cgroup")) -> int | None:
    """Number of CPUs under a cgroup v2 CPU limit (e.g. `docker run --cpus`), or None without a limit."""
    try:
        quota, period = (cgroup / "cpu.max").read_text().split()
    except (OSError, ValueError):
        return None
    if quota == "max":
        return None
    return max(1, int(quota) // int(period))


def exit_with_parent(parent: int, poll_s: float = 1.0) -> None:
    """Exit this worker process once its parent is gone, however the parent ended (e.g. os._exit or SIGKILL).

    Otherwise the worker lives on as an orphan, and keeps the multiprocessing resource tracker, which the server's
    main process waits for on exit, alive. ``parent`` is the PID of the process that started the worker, taken there:
    read in the worker, it would already be that of the new parent if the parent ended before the worker started.
    """
    import os
    import threading
    import time

    def watch():
        while os.getppid() == parent:
            time.sleep(poll_s)
        os._exit(0)

    threading.Thread(target=watch, name="exit-with-parent", daemon=True).start()
