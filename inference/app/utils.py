# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

import logging
import multiprocessing as mp
import time
from pathlib import Path

INTERNAL_ERROR_MESSAGE = "Internal server error"  # the details stay in the server log

LOG_FORMAT = "%(asctime)s.%(msecs)03d %(levelname)s [%(processName)s] %(message)s"


def setup_logging(process_name: str | None = None) -> None:
    """Log every line with its UTC time, level and process, e.g.
    ``2026-12-21 15:22:42.263 INFO [gRPC Server] gRPC server listening on 0.0.0.0:50051``.

    Every process of the server calls this when it starts, as processes started with spawn do not inherit it.
    """
    if process_name:
        mp.current_process().name = process_name
    logging.Formatter.converter = time.gmtime  # UTC, also outside the container, as in `docker logs -t`
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S", force=True)


def cpu_quota(cgroup: Path = Path("/sys/fs/cgroup")) -> int | None:
    """Number of CPUs under a cgroup v2 CPU limit (e.g. `docker run --cpus`), or None without a limit."""
    try:
        quota, period = (cgroup / "cpu.max").read_text().split()
    except (OSError, ValueError):
        return None
    if quota == "max":
        return None
    return max(1, int(quota) // int(period))


def exit_with_parent(poll_s: float = 1.0) -> None:
    """Exit this worker process once its parent is gone, however the parent ended (e.g. os._exit or SIGKILL).

    Otherwise the worker lives on as an orphan, and keeps the multiprocessing resource tracker, which the server's
    main process waits for on exit, alive.
    """
    import os
    import threading
    import time

    parent = os.getppid()

    def watch():
        while os.getppid() == parent:
            time.sleep(poll_s)
        os._exit(0)

    threading.Thread(target=watch, name="exit-with-parent", daemon=True).start()
