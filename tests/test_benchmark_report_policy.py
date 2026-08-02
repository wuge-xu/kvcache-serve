import json
import tempfile
from pathlib import Path

from benchmark import report_generator


def build_result():
    return {
        "benchmark": {
            "workload": "short_prompt",
            "repeat": 3,
            "concurrency": 1,
            "max_tokens": 32,
            "model": "local-llm",
            "kv_policy": "sliding_window",
            "kv_policy_config": {
                "window_size": 16,
            },
            "warmup": 1,
            "started_at": "20260802_170000",
            "total_elapsed_ms": 100.0,
        },
        "summary": {
            "request_count": 9,
            "success_count": 9,
            "error_count": 0,
            "error_rate": 0.0,
            "avg_latency_ms": 20.0,
            "p95_latency_ms": 22.0,
            "avg_ttft_ms": 4.0,
            "p95_ttft_ms": 5.0,
            "avg_itl_ms": 1.0,
            "avg_tokens_per_second": 800.0,
            "avg_kv_cache_tokens": 16.0,
            "avg_kv_cache_memory_mb": 0.000488,
            "avg_kv_cache_memory_bytes": 512.0,
            "avg_completion_tokens": 32.0,
            "avg_prompt_tokens": 12.0,
            "avg_policy_tokens_before": 17.0,
            "avg_policy_tokens_after": 16.0,
            "avg_policy_evicted_tokens": 28.0,
        },
    }


def test_policy_fields_are_loaded():
    with tempfile.TemporaryDirectory() as directory:
        result_path = (
            Path(directory)
            / "benchmark_short_prompt_sliding_window.json"
        )

        result_path.write_text(
            json.dumps(build_result()),
            encoding="utf-8",
        )

        records = (
            report_generator.load_benchmark_files(
                Path(directory)
            )
        )

    assert len(records) == 1

    record = records[0]

    assert record["kv_policy"] == (
        "sliding_window"
    )

    assert "window_size" in (
        record["kv_policy_config"]
    )

    assert (
        record["avg_kv_cache_memory_bytes"]
        == 512.0
    )

    assert (
        record["avg_policy_evicted_tokens"]
        == 28.0
    )


def test_html_distinguishes_policy():
    records = [
        {
            "file": "test.json",
            "workload": "short_prompt",
            "repeat": 3,
            "concurrency": 1,
            "max_tokens": 32,
            "model": "local-llm",
            "kv_policy": "sliding_window",
            "kv_policy_config": '{"window_size": 16}',
            "warmup": 1,
            "started_at": "20260802_170000",
            "total_elapsed_ms": 100.0,
            "request_count": 9,
            "success_count": 9,
            "error_count": 0,
            "error_rate": 0.0,
            "avg_latency_ms": 20.0,
            "p95_latency_ms": 22.0,
            "avg_ttft_ms": 4.0,
            "p95_ttft_ms": 5.0,
            "avg_itl_ms": 1.0,
            "avg_tokens_per_second": 800.0,
            "avg_kv_cache_tokens": 16.0,
            "avg_kv_cache_memory_mb": 0.000488,
            "avg_kv_cache_memory_bytes": 512.0,
            "avg_completion_tokens": 32.0,
            "avg_prompt_tokens": 12.0,
            "avg_policy_tokens_before": 17.0,
            "avg_policy_tokens_after": 16.0,
            "avg_policy_evicted_tokens": 28.0,
        }
    ]

    html = report_generator.make_html(
        records
    )

    assert "sliding_window" in html
    assert "window_size" in html
    assert "short_prompt | sliding_window" in html
    assert "KV Memory Bytes" in html
    assert "Evicted Tokens" in html


def main():
    test_policy_fields_are_loaded()
    test_html_distinguishes_policy()

    print(
        "[PASS] Benchmark Report Policy "
        "tests completed"
    )


if __name__ == "__main__":
    main()
