from llm_inference_opt.app.engines.router import get_engine, list_backends


def test_list_backends_contains_expected():
    backends = list_backends()
    assert {"naive", "optimized", "quantized"}.issubset(set(backends))


def test_get_engine_returns_instance():
    engine = get_engine("naive")
    assert engine.backend_name == "naive"

    optimized = get_engine("optimized")
    assert optimized.backend_name == "optimized"
