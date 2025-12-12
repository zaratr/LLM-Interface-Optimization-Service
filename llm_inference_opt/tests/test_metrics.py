from llm_inference_opt.app.services.metrics import MetricsTracker


def test_metrics_tracker_records_and_summarizes():
    tracker = MetricsTracker(window_size=5)
    tracker.record("naive", latency_ms=100, completion_tokens=10, prompt_tokens=5)
    tracker.record("naive", latency_ms=200, completion_tokens=8, prompt_tokens=4)
    summary = tracker.serialize()

    assert summary["naive"]["requests"] == 2
    latency = summary["naive"]["latency_ms"]
    assert latency["p50"] >= 100
    assert summary["naive"]["total_tokens"] == (10 + 5) + (8 + 4)
