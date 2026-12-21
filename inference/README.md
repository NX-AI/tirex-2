# TiRex Inference Server

This docker container runs the TiRex model and provides the following APIs to interact with the model:
- **HTTP API**
- **gRPC streaming API** (TiRex-2 PRO)
- **MQTT**
- **MCP**

## Using the docker container

These images are Linux containers. The CPU image targets `linux/amd64` and `linux/arm64`; run it on Linux, macOS, or Windows with Docker Desktop's Linux container backend. The GPU image is a CUDA Linux image for `linux/amd64`; run it on Linux with the NVIDIA Container Toolkit or on Windows with Docker Desktop's WSL2 backend and NVIDIA WSL GPU support.

### HTTP API

Run the CPU container on Linux/macOS Bash:
```bash
docker run -it -p 8000:8000 ghcr.io/nx-ai/tirex2-cpu
```

Run the CPU container on Windows PowerShell:
```powershell
docker run -it -p 8000:8000 ghcr.io/nx-ai/tirex2-cpu
```

Run the GPU container on a Linux host with NVIDIA GPU support:
```bash
docker run -it --gpus 1 -p 8000:8000 ghcr.io/nx-ai/tirex2-gpu
```

Run the GPU container on Windows PowerShell:
```powershell
docker run -it --gpus 1 -p 8000:8000 ghcr.io/nx-ai/tirex2-gpu
```

On startup, each worker loads the model and runs warmup forecasts for all batch sizes up to `MAX_WORKER_BATCH_SIZE`, so kernels are compiled before the first request instead of delaying it. Startup takes about 20–40 seconds, depending on the hardware and the number of workers. The `/health` endpoint responds once all workers are ready.

When the container is running and has the model loaded, it exposes the HTTP API at [http://localhost:8000/](http://localhost:8000/). Swagger documentation of the API is provided at [http://localhost:8000/docs](http://localhost:8000/docs).

**Bash:**
```bash

# Univariate series
curl -s -X POST "http://localhost:8000/univariate/forecast/mean" \
  -H 'Content-Type: application/json' \
  -d '{
        "context": [[1, 2, 3, 4, 5, 6, 7, 8]],
        "prediction_length": 5
      }'

# Univariate batch (batch size 2): two independent series forecast in a single request
curl -s -X POST "http://localhost:8000/univariate/forecast/mean" \
  -H 'Content-Type: application/json' \
  -d '{
        "context": [[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]],
        "prediction_length": 5
      }'

# Multivariate (multi-target) series
curl -s -X POST "http://localhost:8000/multivariate/forecast/mean" \
  -H 'Content-Type: application/json' \
  -d '{
        "context": [{"target": [[1, 2, 3, 4, 5, 6, 7, 8], [10, 20, 30, 40, 50, 60, 70, 80]]}],
        "prediction_length": 5
      }'

# Multivariate batch (batch size 2): two independent multi-target series in a single request
curl -s -X POST "http://localhost:8000/multivariate/forecast/mean" \
  -H 'Content-Type: application/json' \
  -d '{
        "context": [
          {"target": [[1, 2, 3, 4, 5, 6, 7, 8], [10, 20, 30, 40, 50, 60, 70, 80]]},
          {"target": [[8, 7, 6, 5, 4, 3, 2, 1], [80, 70, 60, 50, 40, 30, 20, 10]]}
        ],
        "prediction_length": 5
      }'

# Multivariate with future covariates
curl -s -X POST "http://localhost:8000/multivariate/forecast/mean" \
  -H 'Content-Type: application/json' \
  -d '{
        "context": [{
          "target": [[1, 2, 3, 4, 5, 6, 7, 8]],
          "future_covariates": [[0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]]
        }],
        "prediction_length": 5
      }'

# Multivariate with future covariates, batch (batch size 2): two independent series in a single request
curl -s -X POST "http://localhost:8000/multivariate/forecast/mean" \
  -H 'Content-Type: application/json' \
  -d '{
        "context": [
          {
            "target": [[1, 2, 3, 4, 5, 6, 7, 8]],
            "future_covariates": [[0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]]
          },
          {
            "target": [[8, 7, 6, 5, 4, 3, 2, 1]],
            "future_covariates": [[1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]]
          }
        ],
        "prediction_length": 5
      }'
```

**Python:**
```python
import requests

# Univariate series
resp = requests.post(
    f"http://localhost:8000/univariate/forecast/mean",
    json={"context": [[1, 2, 3, 4, 5, 6, 7, 8]], "prediction_length": 5},
)
print(resp.json())

# Univariate batch (batch size 2): two independent series forecast in a single request
resp = requests.post(
    f"http://localhost:8000/univariate/forecast/mean",
    json={"context": [[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]], "prediction_length": 5},
)
print(resp.json())

# Multivariate (multi-target) series
resp = requests.post(
    f"http://localhost:8000/multivariate/forecast/mean",
    json={
        "context": [{"target": [[1, 2, 3, 4, 5, 6, 7, 8], [10, 20, 30, 40, 50, 60, 70, 80]]}],
        "prediction_length": 5,
    },
)
print(resp.json())

# Multivariate batch (batch size 2): two independent multi-target series in a single request
resp = requests.post(
    f"http://localhost:8000/multivariate/forecast/mean",
    json={
        "context": [
            {"target": [[1, 2, 3, 4, 5, 6, 7, 8], [10, 20, 30, 40, 50, 60, 70, 80]]},
            {"target": [[8, 7, 6, 5, 4, 3, 2, 1], [80, 70, 60, 50, 40, 30, 20, 10]]},
        ],
        "prediction_length": 5,
    },
)
print(resp.json())

# Multivariate with future covariates
resp = requests.post(
    f"http://localhost:8000/multivariate/forecast/mean",
    json={
        "context": [{
            "target": [[1, 2, 3, 4, 5, 6, 7, 8]],
            "future_covariates": [[0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]],
        }],
        "prediction_length": 5,
    },
)
print(resp.json())

# Multivariate with future covariates, batch (batch size 2): two independent series in a single request
resp = requests.post(
    f"http://localhost:8000/multivariate/forecast/mean",
    json={
        "context": [
            {
                "target": [[1, 2, 3, 4, 5, 6, 7, 8]],
                "future_covariates": [[0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]],
            },
            {
                "target": [[8, 7, 6, 5, 4, 3, 2, 1]],
                "future_covariates": [[1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]],
            },
        ],
        "prediction_length": 5,
    },
)
print(resp.json())
```

Every request is batched, so provide a list of timeseries as context, even when you only forecast a single timeseries. Bigger batch sizes are more efficient for the hardware. A request can contain at most `MAX_REQUEST_BATCH_SIZE` series. Requests are also batched across clients: while the model runs, new requests collect in a queue, and as soon as the model is finished, the queued requests are forecast together, in batches of up to `MAX_WORKER_BATCH_SIZE` series. When the server is overloaded and requests wait longer than `MAX_QUEUE_WAIT_S` in the queue, new and waiting requests are rejected with HTTP status 503, so clients can retry later. Invalid requests, for example with too many series or with future covariates that are too short, are rejected with HTTP status 422 and an `error_message`. With `MODEL_WORKERS` above 1, several model instances process batches in parallel, see [Choosing the number of workers](#choosing-the-number-of-workers).

The HTTP API also provides `/univariate/forecast/quantiles` and `/multivariate/forecast/quantiles`, where the 10, 20, 30, 40, 50 (mean), 60, 70, 80 and 90% quantiles are returned, using the same arguments as the `/univariate/forecast/mean` and `/multivariate/forecast/mean` endpoints respectively.

### Streaming API (TiRex-2 PRO)

Streaming forecasts need TiRex-2 PRO installed next to the server. Without it, the streaming endpoints answer with HTTP status 501 and a message that streaming requires a TiRex-2 PRO license.

Every request sends the **full context** of the stream, as for the batch endpoints: `target` as `[variates, steps]`, `past_covariates` over the same steps and `future_covariates` over the same steps plus at least `prediction_length` steps ahead (more are used up to the model's 320-step window). The first request sends no `stream_id`; the server starts the stream, creates its `stream_id` (a UUID) and returns it with the forecast. Later requests send that `stream_id` with the grown context. The server keeps, per stream, its state and the length of the context seen, so only the steps beyond that length run through the model and the cost of a request does not grow with the history.

The context is the source of truth, the state on the server only a cache: a stream the server does not know (closed, expired, evicted or lost with a restart), or a context shorter than the one seen, is started again from the context under a new `stream_id`. Always use the `stream_id` of the latest response. The context must only grow, i.e. contain every observation since the stream started; a sliding window of constant length would look like no new observations.

```python
import requests

url = "http://localhost:8000/streaming/forecast/mean"
context = [0, 1, 2, 3, 4, 5, 6, 7]
# start the stream; the server returns its id
response = requests.post(url, json={"target": [context], "prediction_length": 4}).json()
print(response["forecast"])
# continue it with the grown context; only the 2 new steps run through the model
context += [8, 9]
response = requests.post(url, json={"stream_id": response["stream_id"], "target": [context], "prediction_length": 4}).json()
print(response["forecast"])
# close the stream when done
requests.delete(f"http://localhost:8000/streaming/{response['stream_id']}")
```

Both endpoints return `{"stream_id": ..., "forecast": ...}`, where `forecast` is `[variate][timestep]` for `/streaming/forecast/mean` and `[variate][quantile][timestep]` for `/streaming/forecast/quantiles`. Streams unused for `STREAM_TTL_S` seconds are dropped, as are the least recently used ones beyond `MAX_STREAMS`; `DELETE /streaming/{stream_id}` answers 404 for them. A rejected update (422) ends its stream as well, so that a stream never continues past a request it did not take; the next request with the full context starts the stream again under a new id. A recovered stream forecasts like a stream started on the same context, which is close to, but not exactly, the stream it replaces, since a stream fixes its scaling on the history it starts with. All streams run in one streaming worker, which keeps the updates of each stream in order.

**Updates at every step or by whole patches.** A stream forecasts after any number of new steps (`"recut": true`, the default): every forecast re-reads the last `STREAM_RECUT_PATCHES` patches of 32 steps, cut so that they end at the latest observation. A stream whose context only ever grows by whole patches can send `"recut": false` with its first request: later requests must then add a multiple of 32 steps (others answer 422), and streams without future covariates then read only the new patches, which is cheaper, most of all for short forecasts. `recut` is fixed when a stream starts.

**Scenarios.** For streams with future covariates, `POST /streaming/{stream_id}/scenarios/mean` and `/streaming/{stream_id}/scenarios/quantiles` forecast the stream for several futures of its known covariates, e.g. control plans, without changing it. The body has `future_covariates` as `[scenario][covariate][step]` (at least `prediction_length` steps, from the step after the latest observation), and `prediction_length`. The response is `{"stream_id", "observations_seen", "forecasts"}` with one forecast per scenario, in order, and the context length of the stream they are based on. To act on a scenario, send its values as the future covariates of the next request. A request takes at most `MAX_SCENARIOS` scenarios; the worker runs them in chunks of `SCENARIO_CHUNK`, so that the updates of other streams are not held up; all chunks use the state of the stream when the request arrived, even if it is updated meanwhile.

```python
H = 60  # prediction length
# one future covariate: its values over the history and the next H steps
context = {"target": [history], "future_covariates": [covariate[: len(history) + H]], "prediction_length": H}
stream = requests.post(f"{url}/streaming/forecast/mean", json=context).json()
plans = [plan_a, plan_b, plan_c]  # each a list of the next H values of the covariate
scenarios = requests.post(
    f"{url}/streaming/{stream['stream_id']}/scenarios/mean",
    json={"future_covariates": [[plan] for plan in plans], "prediction_length": H},
).json()["forecasts"]  # [scenario][variate][timestep]
```

### gRPC Streaming API (TiRex-2 PRO)

The streaming API is also served over gRPC, with the contract in [`app/proto/tirex_streaming.proto`](app/proto/tirex_streaming.proto). It is off by default; enable it with `GRPC_ENABLED=1` and publish its port:
```bash
docker run -it -e GRPC_ENABLED=1 -p 8000:8000 -p 50051:50051 ghcr.io/nx-ai/tirex2-cpu
```

- `Stream` (bidirectional): one call is one stream. The first message carries the history the stream starts from, every later message only the observations that arrived since the previous one; the server answers every message with a forecast, in order, and drops the state of the stream when the call ends. A rejected message (e.g. a partial patch for a stream with `recut` false) ends the call with its error, and with it the stream, as over HTTP; start a new call to continue.
- `Forecast` / `Close` (unary): the same contract as `POST /streaming/forecast/*` and `DELETE /streaming/{stream_id}`, with the full context in every request; a rejected `Forecast` ends its stream.
- `Scenarios` (unary): the same contract as `POST /streaming/{stream_id}/scenarios/*`, for streams of either kind.

`recut` is an optional field of the first `Stream` message and of `Forecast`.

Series are float32 tensors with a `shape` and row-major `values`, so they can contain NaN, which JSON cannot. The server runs the standard gRPC health service. Its streams are separate from those of the HTTP API.

### Streaming client example

[`scripts/streaming_client.py`](scripts/streaming_client.py) has a Python client to copy into your code. `create_client` takes the protocol, `"http"` or `"grpc"`, and returns an `HttpTiRexClient` or a `GrpcTiRexClient`; both share the interface of `BaseTiRexClient`. One client is one stream: the first `update` sends the history the stream starts from, every later one only the new observations (`HttpTiRexClient` keeps the full context and `stream_id` the HTTP API needs). `recut=False` makes a stream that only sends whole patches cheaper, and `client.scenarios(plans)` forecasts the stream for several futures of its covariates without changing it.
```python
with create_client("grpc", "localhost:50051", prediction_length=24) as client:  # or "http", "http://localhost:8000"
    forecast = client.update(history)
    for value in new_values:
        forecast = client.update([value])  # numpy [variates, prediction_length]
```
The HTTP client needs `numpy` and `requests`; the gRPC client also `grpcio`, `protobuf` and the generated code in `app/proto`. Run the demo against a container started with `GRPC_ENABLED=1`: `python scripts/streaming_client.py --protocol grpc`.

### MQTT API
The MQTT integration uses **MQTT v5** with a request/reply pattern. TiRex subscribes to the forecast **request** topics and publishes each result back to the **response topic the requester specifies on the request** (the MQTT v5 `Response Topic` property). Every client therefore receives only its own results — there is no shared result topic.

To use the MQTT API you need a **v5-capable** MQTT broker running. For some quick testing, a public test MQTT broker like [broker.emqx.io](https://broker.emqx.io) works (Do not send sensitive data to a public broker!). For testing we also use the [MQTTX CLI](https://mqttx.app/cli).

Install the MQTTX CLI:
```
# Linux x86_64 — standalone binary
curl -sL https://github.com/emqx/MQTTX/releases/latest/download/mqttx-cli-linux-x64 -o mqttx && sudo install mqttx /usr/local/bin/mqttx
```

Start the container with MQTT:
```
docker run -p 8000:8000 -it -e MQTT_ENABLED=1 -e MQTT_BROKER_HOST=broker.emqx.io -e MQTT_BROKER_PORT=1883 ghcr.io/nx-ai/tirex2-cpu
```

Each request must be sent over MQTT v5 and set a **Response Topic** telling TiRex where to publish the result. Optionally set **Correlation Data** to match the reply back to the request. Requests without a Response Topic are rejected.

Subscribe to your own reply topic (choose any topic unique to your client), over MQTT v5:
```
mqttx sub -V 5 -t 'tirex/my-client/result' -h 'broker.emqx.io' -p 1883
```

Send a forecast request, pointing its Response Topic at that reply topic:
```
mqttx pub -V 5 \
  -t 'tirex/univariate/forecast/request' \
  --response-topic 'tirex/my-client/result' \
  --correlation-data '1234' \
  -h 'broker.emqx.io' -p 1883 \
  -m '{"id": "1234", "context": [[0, 1, 2, 3]], "prediction_length": 4}'
```

The result is published to your Response Topic, with the Correlation Data echoed back. Successful results contain `mean` and `quantiles`; if an error happens during processing, the message published to the same Response Topic contains an `error` field instead.

### MCP

Start the docker container as explained in the HTTP API section.

To connect the MCP to a tool like Claude Desktop, follow their [guide](https://modelcontextprotocol.io/docs/develop/connect-local-servers). The following `tirex` line has to be added to the `claude_desktop_config.json` under `mcpServers`:
```json
{
  "mcpServers": {
    "tirex": { "command": "npx", "args": ["-y", "mcp-remote", "http://127.0.0.1:8000/mcp"] }
  }
}
```

## Configuration Options

> Docker images bundle the default `NX-AI/TiRex-2` model configuration and weight and thus do not require Internet access. Override `MODEL_PATH` to use another Hugging Face model ID (which requires downloading) or a local checkpoint.

You can set these env variables when running the container using the -e env flag, like `docker run -e MODEL_DEVICE=cuda ghcr.io/nx-ai/tirex2-cpu`

| Environment Variable                        | Default Value                         | Description                                                     |
| :------------------------------------------ | :------------------------------------ | :-------------------------------------------------------------- |
| **MODEL_PATH**                              | `/opt/models/tirex2` in Docker; `NX-AI/TiRex-2` otherwise | Local checkpoint directory or Hugging Face model ID. |
| **MODEL_DEVICE**                            | `cpu`                                 | Device to run the model on (`cpu` or `cuda`).                   |
| **MODEL_WORKERS**                           | `1`                                   | Number of worker processes, each with its own model instance. See [Choosing the number of workers](#choosing-the-number-of-workers). |
| **MODEL_THREADS**                           | `2`                                   | CPU threads of each worker; `0` divides all CPUs among the workers. See [Choosing the number of workers](#choosing-the-number-of-workers). |
| **MAX_QUEUE_WAIT_S**                        | `8`                                   | Maximum seconds a request may wait in the queue. Beyond that, requests are rejected with HTTP 503. |
| **MAX_WORKER_BATCH_SIZE**                   | `64`                                  | Maximum number of series a worker forecasts in one batch. |
| **MAX_REQUEST_BATCH_SIZE**                  | `2048`                                | Maximum number of series in one request. Larger requests are rejected. |
| **STREAM_TTL_S**                            | `3600`                                | Seconds a stream may stay unused before its state is dropped (streaming, TiRex-2 PRO). |
| **MAX_STREAMS**                             | `10000`                               | Maximum number of streams kept; beyond that, the least recently used ones are dropped (streaming, TiRex-2 PRO). |
| **STREAM_RECUT_PATCHES**                    | `8`                                   | Patches of 32 steps that every forecast reads again, for streams that forecast after every step or have future covariates; more are closer to a batch forecast, fewer are faster (streaming, TiRex-2 PRO). |
| **STREAM_THREADS**                          | `2`                                   | CPU threads of each streaming worker, one per HTTP and gRPC server; `0` gives it as many as each worker with `MODEL_THREADS=0` (streaming, TiRex-2 PRO). |
| **MAX_SCENARIOS**                           | `64`                                  | Maximum number of scenarios per scenario request (streaming, TiRex-2 PRO). |
| **SCENARIO_CHUNK**                          | `8`                                   | Scenarios per task of the streaming worker; other streams are served between the chunks of a request (streaming, TiRex-2 PRO). |
| **HTTP_ENABLED**                            | `1`                                   | Serve the HTTP API (1=True, 0=False).                           |
| **HTTP_HOST**                               | `0.0.0.0`                             | Host the HTTP server binds to.                                  |
| **HTTP_PORT**                               | `8000`                                | Port the HTTP server binds to.                                  |
| **GRPC_ENABLED**                            | `0`                                   | Serve the gRPC streaming API (1=True, 0=False; TiRex-2 PRO).    |
| **GRPC_HOST**                               | `0.0.0.0`                             | Host the gRPC server binds to.                                  |
| **GRPC_PORT**                               | `50051`                               | Port the gRPC server binds to.                                  |
| **GRPC_MAX_MESSAGE_MB**                     | `64`                                  | Maximum size of a gRPC message, in MB.                          |
| **MQTT_ENABLED**                            | `0`                                   | Enable MQTT client functionality (1=True, 0=False).             |
| **MQTT_BROKER_HOST**                        | `None`                                | Hostname or IP address of the MQTT broker.                      |
| **MQTT_BROKER_PORT**                        | `None`                                | Port of the MQTT broker.                                        |
| **MQTT_BROKER_USERNAME**                    | `None`                                | Username for authenticating with the MQTT broker (if required). |
| **MQTT_BROKER_PASSWORD**                    | `None`                                | Password for authenticating with the MQTT broker (if required). |
| **MQTT_CLIENT_ID**                          | `tirex-worker`                        | Stable, unique client id so the broker can resume the session on reconnect. |
| **MQTT_SESSION_EXPIRY**                     | `3600`                                | Seconds the broker retains the session (and queued requests) while disconnected. |
| **MQTT_TOPIC_UNIVARIATE_FORECAST**          | `tirex/univariate/forecast/request`   | Topic to subscribe to for univariate forecast requests.         |
| **MQTT_TOPIC_MULTIVARIATE_FORECAST**        | `tirex/multivariate/forecast/request` | Topic to subscribe to for multivariate forecast requests.       |

### Choosing the number of workers

Each worker has its own model instance and processes batches in parallel.
- **CPU:** each worker uses `MODEL_THREADS` threads (default 2), and each streaming worker `STREAM_THREADS` (default 2). Few threads per process keep the processes from slowing each other down: with all cores per process, forecasts became several times slower and much less steady on a laptop CPU with fast and slow cores, and when the processes run at the same time. On a machine with many equal cores, raise the threads or the workers for more throughput, so that all processes together use at most the cores. `MODEL_THREADS=0` divides all cores among the workers; CPU limits such as `docker run --cpus` are respected.
- **GPU:** the workers are spread over the GPUs. Use one worker per GPU.

Use the [load test](#load-test) to find the best setting for your hardware and traffic.

## Build and run the docker container

### CPU Container

Build the CPU image on Linux/macOS Bash or Windows PowerShell:
```bash
cd inference
docker build -f Dockerfile.cpu -t tirex2-inference-cpu .
```

Run the CPU container on Linux/macOS Bash:
```bash
docker run --rm -p 8000:8000 tirex2-inference-cpu
```

Run the CPU container on Windows PowerShell:
```powershell
docker run --rm -p 8000:8000 tirex2-inference-cpu
```

### GPU Container

Build the GPU Docker image:
```bash
docker build -f Dockerfile.gpu -t tirex2-inference-gpu .
```

Run the GPU container on a Linux host with NVIDIA GPU support:
```bash
docker run --rm --gpus 1 -p 8000:8000 tirex2-inference-gpu
```

Run the GPU container on Windows PowerShell:
```powershell
docker run --rm --gpus 1 -p 8000:8000 tirex2-inference-gpu
```

## Development Setup

### Install Python dependencies:
```
pip install -r requirements.txt -r requirements-dev.txt
```

### Run the server:
```
python -m app.main
```

### Run Tests:
Run while starting the server locally:
```
pytest tests
```

Run tests against a running container:
```bash
TEST_START_SERVER=0 TEST_PORT=8000 pytest tests -s
```

On Windows PowerShell:
```powershell
$env:TEST_START_SERVER="0"
$env:TEST_PORT="8000"
pytest tests -s
```

### Load Test:
Start a container and run increasing numbers of concurrent clients against it. The script reports throughput, latency percentiles and errors:
```bash
python scripts/loadtest.py --image ghcr.io/nx-ai/tirex2-cpu --concurrency 1 2 4 8 --duration 30
```

Use `--url http://localhost:8000` to target a server that is already running. See `python scripts/loadtest.py --help` for the endpoint, batch size, context length, `--cpus` limit and error-rate threshold options.

## License

TiRex-2 is licensed under the [Apache License 2.0](../LICENSE).
