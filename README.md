# LLM Inference Optimization Service

A FastAPI application demonstrating production-grade LLM inference backend strategies: batching, quantization, **dynamic LoRA adapter routing**, and **speculative decoding** — the standard toolkit for high-throughput, low-latency LLM serving in 2026.

## Backends

| Backend | Technique | 2026 Relevance |
|---|---|---|
| `naive` | Single-request HuggingFace-style | Baseline |
| `optimized` | Continuous batching | Standard throughput pattern |
| `quantized` | 4-bit / GGUF simulation | Reduced memory footprint |
| `lora` | **Dynamic LoRA adapter routing** | Hot-swap fine-tuned adapters per-request on a shared base model |
| `speculative` | **Speculative decoding** | Draft-model proposal + target-model parallel verification for 2–4× token throughput |

## Features
- `/infer` routes requests to any backend; `lora` accepts an optional `adapter_id` to pin the adapter.
- Dynamic LoRA engine maintains an LRU cache of warm adapters, showing cache-hit vs cold-load latency.
- Speculative engine samples acceptance rate from a Beta distribution to model realistic draft-model variance.
- `/metrics` endpoint aggregates latency percentiles, token throughput, and request counters per backend.
- Benchmark script for concurrent load comparison across all five backends.
- Dockerfile and docker-compose for containerised deployment.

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

### Example requests
```bash
# Optimised batching (baseline)
curl -X POST http://localhost:8000/infer \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello", "model_backend": "optimized", "max_tokens": 8}'

# Dynamic LoRA — explicit adapter
curl -X POST http://localhost:8000/infer \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Write a Python function", "model_backend": "lora", "adapter_id": "code-python"}'

# Dynamic LoRA — adapter inferred from prompt keywords
curl -X POST http://localhost:8000/infer \
  -H "Content-Type: application/json" \
  -d '{"prompt": "SELECT * FROM orders WHERE status", "model_backend": "lora"}'

# Speculative decoding
curl -X POST http://localhost:8000/infer \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Summarise the quarterly report", "model_backend": "speculative", "max_tokens": 64}'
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
- `LLM_OPT_DEFAULT_BACKEND`: default backend (`naive`|`optimized`|`quantized`|`lora`|`speculative`).
- `LLM_OPT_MAX_BATCH_SIZE`: maximum batch size for the optimized backend.
- `LLM_OPT_MAX_BATCH_WAIT_MS`: time window to wait for additional requests before processing a batch.

## LoRA Adapter Registry
The `lora` backend ships with six task adapters. Specify `adapter_id` in the request body or let the engine infer the adapter from prompt keywords.

| adapter_id | Task | Prompt keywords |
|---|---|---|
| `code-python` | Code generation | `def`, `class`, `import` |
| `code-sql` | SQL generation | `SELECT`, `FROM`, `JOIN` |
| `summarization` | Summarisation | `summarize`, `tldr` |
| `classification` | Text classification | `classify`, `category` |
| `translation` | Translation | `translate`, `in french` |
| `qa-extractive` | Extractive QA | *(default fallback)* |

## How Speculative Decoding Works
The `speculative` backend simulates a two-model setup:
1. **Draft model** proposes `K=4` tokens per round (fast, cheap).
2. **Target model** verifies all `K` tokens in a single parallel pass.
3. Accepted tokens are kept; the first rejected token triggers a single correction step.

Acceptance rate is sampled from a Beta distribution each request, producing realistic latency variance. Real implementations: vLLM speculative decoding, Medusa, EAGLE.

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
