# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_path: str = "NX-AI/TiRex-2"
    model_device: str = "cpu"
    model_workers: int = 1
    # CPU threads of each model worker; 0: all CPUs, divided among the model workers. Few threads per process keep
    # the processes from slowing each other down, also on CPUs with fast and slow cores.
    model_threads: int = 2
    max_queue_wait_s: float = 8.0
    max_worker_batch_size: int = 64
    max_request_batch_size: int = 2048

    # streaming (TiRex-2 PRO): streams unused for stream_ttl_s seconds are dropped, as are the least recently
    # used ones beyond max_streams
    stream_ttl_s: float = 3600.0
    max_streams: int = 10000
    # patches that every forecast reads again (re-cut streams and streams with future covariates); more are closer
    # to a batch forecast, fewer are faster
    stream_recut_patches: int = 8
    # CPU threads of each streaming worker (one per HTTP and gRPC server); 0: as many as each model worker gets with
    # model_threads=0
    stream_threads: int = 2
    # scenarios per request, and per task of the streaming worker so that other streams are served in between
    max_scenarios: int = 64
    scenario_chunk: int = 8

    http_enabled: int = 1
    http_port: int = 8000
    http_host: str = "0.0.0.0"

    # gRPC streaming API (TiRex-2 PRO), see app/proto/tirex_streaming.proto
    grpc_enabled: int = 0
    grpc_port: int = 50051
    grpc_host: str = "0.0.0.0"
    grpc_max_message_mb: int = 64

    mqtt_enabled: int = 0
    mqtt_broker_host: str | None = None
    mqtt_broker_port: int | None = None
    mqtt_broker_username: str | None = None
    mqtt_broker_password: str | None = None
    mqtt_client_id: str = "tirex-worker"
    mqtt_session_expiry: int = 3600

    mqtt_topic_univariate_forecast: str = "tirex/univariate/forecast/request"
    mqtt_topic_multivariate_forecast: str = "tirex/multivariate/forecast/request"
