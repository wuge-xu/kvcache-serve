from benchmark import run_benchmark


class FakeResponse:
    status_code = 200
    text = ""

    def json(self):
        return {
            "request_id": "benchmark-test",
            "model": "test-model",
            "backend": "transformers",
            "device": "cpu",
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "latency_ms": 5.0,
            "ttft_ms": 2.0,
            "avg_itl_ms": 1.0,
            "tokens_per_second": 800.0,
            "kv_cache_tokens": 4,
            "kv_cache_memory_bytes": 128,
            "kv_cache_memory_mb": 0.000122,
            "kv_policy": "sliding_window",
            "kv_policy_applied_count": 4,
            "kv_policy_tokens_before": 5,
            "kv_policy_tokens_after": 4,
            "kv_policy_evicted_tokens": 9,
        }


def test_parse_policy_config():
    config = run_benchmark.parse_json_object(
        '{"window_size": 16}'
    )

    assert config == {
        "window_size": 16,
    }

    try:
        run_benchmark.parse_json_object(
            "[1, 2]"
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "non-object config was accepted"
        )


def test_request_contains_policy():
    captured = {}

    original_post = (
        run_benchmark.requests.post
    )

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["payload"] = json
        captured["timeout"] = timeout
        return FakeResponse()

    try:
        run_benchmark.requests.post = fake_post

        result = run_benchmark.send_request(
            "http://localhost:18000",
            "hello",
            8,
            "local-llm",
            "sliding_window",
            {
                "window_size": 16,
            },
        )
    finally:
        run_benchmark.requests.post = (
            original_post
        )

    assert result["success"] is True
    assert captured["payload"][
        "kv_policy"
    ] == "sliding_window"

    assert captured["payload"][
        "kv_policy_config"
    ] == {
        "window_size": 16,
    }

    assert result["kv_policy_config"] == {
        "window_size": 16,
    }


def test_summary_contains_policy_metrics():
    summary = run_benchmark.summarize(
        [
            {
                "success": True,
                "latency_ms": 5.0,
                "ttft_ms": 2.0,
                "avg_itl_ms": 1.0,
                "tokens_per_second": 800.0,
                "kv_cache_tokens": 4,
                "kv_cache_memory_bytes": 128,
                "kv_cache_memory_mb": 0.000122,
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "kv_policy_tokens_before": 5,
                "kv_policy_tokens_after": 4,
                "kv_policy_evicted_tokens": 9,
            }
        ]
    )

    assert summary[
        "avg_kv_cache_memory_bytes"
    ] == 128.0

    assert summary[
        "avg_policy_tokens_before"
    ] == 5.0

    assert summary[
        "avg_policy_tokens_after"
    ] == 4.0

    assert summary[
        "avg_policy_evicted_tokens"
    ] == 9.0


def main():
    test_parse_policy_config()
    test_request_contains_policy()
    test_summary_contains_policy_metrics()

    print(
        "[PASS] Benchmark Policy "
        "tests completed"
    )


if __name__ == "__main__":
    main()
