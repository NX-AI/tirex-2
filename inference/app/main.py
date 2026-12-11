# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

import atexit
import multiprocessing as mp
import os
import signal
import sys
import time

from app.config import Settings


def shutdown_pools(*pools):
    """Stop the worker processes of the pools.

    A server process must do so before it exits: on exit, multiprocessing joins the worker processes before the
    executors tell them to stop, which deadlocks and leaves the workers running.
    """
    for pool in pools:
        if pool is not None:
            pool.executor.shutdown(wait=True, cancel_futures=True)


def run_http():
    # uvicorn re-raises the SIGTERM it shut down on; as KeyboardInterrupt, the pools below are still shut down
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    import uvicorn

    from app import http_server

    settings = Settings()
    try:
        uvicorn.run(http_server.app, host=settings.http_host, port=settings.http_port)
    finally:
        shutdown_pools(http_server.model_pool, http_server.stream_pool)


def run_grpc():
    import asyncio

    from app.grpc_server import serve

    asyncio.run(serve(Settings()))


def run_mqtt():
    from app.mqtt_server import TirexMQTTClient

    settings = Settings()
    client = TirexMQTTClient(settings)
    client.connect()


def main():
    mp.set_start_method("spawn", force=True)
    # Stop on SIGINT and SIGTERM (docker stop), also when SIGINT is inherited as ignored (background jobs).
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    settings = Settings()

    processes: list[mp.Process] = []

    if settings.http_enabled == 1:
        processes.append(mp.Process(target=run_http, name="HTTP Server"))
    if settings.grpc_enabled == 1:
        processes.append(mp.Process(target=run_grpc, name="gRPC Server"))
    if settings.mqtt_enabled == 1:
        processes.append(mp.Process(target=run_mqtt, name="MQTT Server"))

    def stop_processes():
        for p in processes:
            if p.is_alive():
                # Allow servers to unwind and join their model workers on shutdown.
                if os.name == "posix":
                    os.kill(p.pid, signal.SIGINT)
                else:
                    p.terminate()

        for p in processes:
            if p.is_alive():
                p.join(timeout=10)

        for p in processes:
            if p.is_alive():
                p.kill()

    atexit.register(stop_processes)

    for p in processes:
        p.start()

    try:
        while True:
            for p in processes:
                if p.exitcode is not None:
                    stop_processes()
                    sys.exit(p.exitcode)
            time.sleep(1)
    except KeyboardInterrupt:
        stop_processes()
        sys.exit(130)


if __name__ == "__main__":
    main()
