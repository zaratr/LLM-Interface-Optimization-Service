# LLM Inference Optimization Service

A demo FastAPI application showing how to compare naive, optimized (batched), and quantized inference backends for large language models. The project simulates backend performance characteristics and exposes metrics to illustrate throughput and latency trade-offs.

## Features
- `/infer` endpoint routes requests to naive, optimized (batched), or quantized engines.
- `/metrics` endpoint aggregates latency percentiles, token throughput, and request counters.
- Simulated batching behavior demonstrates higher throughput for the optimized backend.
- Benchmark script to compare backends under concurrent load.
- Dockerfile and docker-compose for easy containerized deployment.

## Quickstart

### Install dependencies
```
pip install -r requirements.txt
```

### Run the API
```
uvicorn llm_inference_opt.app.main:app --reload
```
Visit `http://localhost:8000/docs` for interactive API docs.

### Example request
```bash
curl -X POST http://localhost:8000/infer \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello", "model_backend": "optimized", "max_tokens": 8}'
```

### View metrics
```
curl http://localhost:8000/metrics
```

### Run benchmarks
Start the API locally (see above) then run:
```
python llm_inference_opt/scripts/run_benchmark.py
```

## Configuration
Environment variables prefixed with `LLM_OPT_` control behavior:
- `LLM_OPT_DEFAULT_BACKEND`: default backend when none is specified (`naive`|`optimized`|`quantized`).
- `LLM_OPT_MAX_BATCH_SIZE`: maximum batch size for the optimized backend.
- `LLM_OPT_MAX_BATCH_WAIT_MS`: time window to wait for additional requests before processing a batch.

## Project Structure
```
llm_inference_opt/
  app/
    main.py              # FastAPI entrypoint
    config.py            # Settings via environment variables
    api/                 # Route handlers
    core/                # Schemas, logging, timing utilities
    engines/             # Backend implementations
    services/            # Metrics and batching utilities
  scripts/
    run_benchmark.py     # Simple load generator
  tests/                 # Pytest suite
```

## Notes
- Engines are lightweight simulations so they run quickly in constrained environments. The structure mirrors real integrations (e.g., transformers, vLLM, or llama.cpp) so you can drop in production-grade engines later.
