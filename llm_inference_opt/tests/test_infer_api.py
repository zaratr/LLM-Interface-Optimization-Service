import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from llm_inference_opt.app.main import app


client = TestClient(app)


def test_infer_naive_backend():
    response = client.post(
        "/infer",
        json={"prompt": "hello world", "model_backend": "naive", "max_tokens": 4},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["backend"] == "naive"
    assert payload["completion_tokens"] == 4
    assert "output" in payload


def test_infer_invalid_stream_flag():
    response = client.post(
        "/infer",
        json={"prompt": "test", "stream": True},
    )
    assert response.status_code == 400
