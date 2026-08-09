import unittest
from unittest.mock import patch

from benchmark import run_benchmark


class FakeResponse:
    def __init__(
        self,
        payload,
        status_code=200,
    ):
        self._payload = payload
        self.status_code = status_code
        self.text = "fake response"

    def json(self):
        return self._payload


def build_transformers_result(
    latency_ms=10.0,
    client_elapsed_ms=12.0,
    completion_tokens=8,
):
    return {
        "success": True,
        "backend": "transformers",
        "model": "tiny-gpt2",
        "latency_ms": latency_ms,
        "client_elapsed_ms": (
            client_elapsed_ms
        ),
        "gateway_overhead_ms": (
            client_elapsed_ms
            - latency_ms
        ),
        "prefill_ms": 2.0,
        "decode_ms": 8.0,
        "ttft_ms": 2.5,
        "avg_itl_ms": 1.0,
        "tokens_per_second": 800.0,
        "prompt_tokens": 10,
        "completion_tokens": (
            completion_tokens
        ),
        "total_tokens": (
            10
            + completion_tokens
        ),
        "kv_cache_tokens": 18,
        "kv_cache_memory_bytes": 576,
        "kv_cache_memory_mb": (
            0.000549
        ),
        "kv_policy_tokens_before": 18,
        "kv_policy_tokens_after": 18,
        "kv_policy_evicted_tokens": 0,
        "metrics_available": {
            "ttft": True,
            "itl": True,
            "prefill_decode": True,
            "kv_cache": True,
            "policy_runtime": True,
        },
    }


def build_vllm_result():
    return {
        "success": True,
        "backend": "vllm",
        "model": "fake-qwen",
        "latency_ms": 20.0,
        "client_elapsed_ms": 22.0,
        "gateway_overhead_ms": 2.0,
        "prefill_ms": 0.0,
        "decode_ms": 0.0,
        "ttft_ms": 0.0,
        "avg_itl_ms": 0.0,
        "tokens_per_second": 400.0,
        "prompt_tokens": 12,
        "completion_tokens": 8,
        "total_tokens": 20,
        "kv_cache_tokens": 0,
        "kv_cache_memory_bytes": 0,
        "kv_cache_memory_mb": 0.0,
        "kv_policy_tokens_before": 0,
        "kv_policy_tokens_after": 0,
        "kv_policy_evicted_tokens": 0,
        "metrics_available": {
            "ttft": False,
            "itl": False,
            "prefill_decode": False,
            "kv_cache": False,
            "policy_runtime": False,
        },
    }


class PercentileTests(
    unittest.TestCase
):
    def test_percentiles(
        self,
    ):
        values = [
            10.0,
            20.0,
            30.0,
            40.0,
            50.0,
        ]

        self.assertEqual(
            run_benchmark.percentile(
                values,
                50,
            ),
            30.0,
        )

        self.assertEqual(
            run_benchmark.percentile(
                values,
                95,
            ),
            50.0,
        )


class MetricAvailabilityTests(
    unittest.TestCase
):
    def test_vllm_metrics_are_marked_unavailable(
        self,
    ):
        availability = (
            run_benchmark
            .infer_metric_availability(
                {
                    "backend": "vllm",
                    "ttft_ms": 0.0,
                    "avg_itl_ms": 0.0,
                    "kv_cache_tokens": 0,
                    "kv_cache_memory_bytes": 0,
                }
            )
        )

        self.assertFalse(
            availability["ttft"]
        )

        self.assertFalse(
            availability["itl"]
        )

        self.assertFalse(
            availability[
                "kv_cache"
            ]
        )

    def test_transformers_metrics_are_available(
        self,
    ):
        availability = (
            run_benchmark
            .infer_metric_availability(
                {
                    "backend": (
                        "transformers"
                    ),
                    "ttft_ms": 2.0,
                    "avg_itl_ms": 1.0,
                    "prefill_ms": 2.0,
                    "decode_ms": 8.0,
                    "kv_cache_tokens": 10,
                    "kv_cache_memory_bytes": 320,
                    "kv_policy_applied_count": 1,
                    "kv_policy_tokens_before": 10,
                    "kv_policy_tokens_after": 10,
                    "kv_policy_evicted_tokens": 0,
                }
            )
        )

        self.assertTrue(
            availability["ttft"]
        )

        self.assertTrue(
            availability[
                "kv_cache"
            ]
        )


class ServingSummaryTests(
    unittest.TestCase
):
    def test_summary_calculates_serving_throughput(
        self,
    ):
        results = [
            build_transformers_result(
                latency_ms=10.0,
                client_elapsed_ms=12.0,
                completion_tokens=8,
            ),
            build_transformers_result(
                latency_ms=20.0,
                client_elapsed_ms=22.0,
                completion_tokens=8,
            ),
            build_transformers_result(
                latency_ms=30.0,
                client_elapsed_ms=32.0,
                completion_tokens=8,
            ),
            build_transformers_result(
                latency_ms=40.0,
                client_elapsed_ms=42.0,
                completion_tokens=8,
            ),
        ]

        summary = (
            run_benchmark.summarize(
                results,
                total_elapsed_ms=1000.0,
            )
        )

        self.assertEqual(
            summary[
                "request_count"
            ],
            4,
        )

        self.assertEqual(
            summary[
                "success_count"
            ],
            4,
        )

        self.assertEqual(
            summary[
                "request_throughput_rps"
            ],
            4.0,
        )

        self.assertEqual(
            summary[
                "success_throughput_rps"
            ],
            4.0,
        )

        self.assertEqual(
            summary[
                "total_completion_tokens"
            ],
            32,
        )

        self.assertEqual(
            summary[
                "output_token_throughput_tps"
            ],
            32.0,
        )

        self.assertEqual(
            summary[
                "p50_client_latency_ms"
            ],
            32.0,
        )

        self.assertEqual(
            summary[
                "p95_client_latency_ms"
            ],
            42.0,
        )

    def test_vllm_zero_metrics_are_not_averaged(
        self,
    ):
        summary = (
            run_benchmark.summarize(
                [
                    build_vllm_result(),
                    build_vllm_result(),
                ],
                total_elapsed_ms=500.0,
            )
        )

        self.assertIsNone(
            summary["avg_ttft_ms"]
        )

        self.assertIsNone(
            summary["avg_itl_ms"]
        )

        self.assertIsNone(
            summary[
                "avg_kv_cache_tokens"
            ]
        )

        self.assertIsNone(
            summary[
                "avg_kv_cache_memory_mb"
            ]
        )

        self.assertEqual(
            summary[
                "metric_availability"
            ]["ttft"][
                "available_requests"
            ],
            0,
        )

        self.assertFalse(
            summary[
                "metric_availability"
            ]["ttft"]["complete"]
        )

        self.assertEqual(
            summary[
                "observed_backends"
            ],
            ["vllm"],
        )

    def test_mixed_backend_metrics_only_use_available_requests(
        self,
    ):
        summary = (
            run_benchmark.summarize(
                [
                    build_transformers_result(),
                    build_vllm_result(),
                ],
                total_elapsed_ms=500.0,
            )
        )

        self.assertEqual(
            summary["avg_ttft_ms"],
            2.5,
        )

        self.assertEqual(
            summary[
                "metric_availability"
            ]["ttft"][
                "available_requests"
            ],
            1,
        )

        self.assertFalse(
            summary[
                "metric_availability"
            ]["ttft"]["complete"]
        )


class SendRequestTests(
    unittest.TestCase
):
    @patch(
        "benchmark.run_benchmark."
        "requests.post"
    )
    def test_vllm_response_gets_metric_availability(
        self,
        post,
    ):
        post.return_value = FakeResponse(
            {
                "request_id": "request-1",
                "backend": "vllm",
                "model": "fake-qwen",
                "device": "remote-vllm",
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "latency_ms": 10.0,
                "prefill_ms": 0.0,
                "decode_ms": 0.0,
                "ttft_ms": 0.0,
                "avg_itl_ms": 0.0,
                "tokens_per_second": 500.0,
                "kv_cache_tokens": 0,
                "kv_cache_memory_bytes": 0,
                "kv_cache_memory_mb": 0.0,
                "kv_policy": "noop",
                "kv_policy_applied_count": 0,
                "kv_policy_tokens_before": 0,
                "kv_policy_tokens_after": 0,
                "kv_policy_evicted_tokens": 0,
            }
        )

        result = (
            run_benchmark.send_request(
                "http://localhost:18000",
                "hello",
                8,
                "vllm",
                "noop",
                {},
                request_timeout=5,
            )
        )

        self.assertTrue(
            result["success"]
        )

        self.assertFalse(
            result[
                "metrics_available"
            ]["ttft"]
        )

        self.assertFalse(
            result[
                "metrics_available"
            ]["kv_cache"]
        )

        self.assertGreaterEqual(
            result[
                "gateway_overhead_ms"
            ],
            0.0,
        )

        self.assertEqual(
            post.call_args.kwargs[
                "timeout"
            ],
            5,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)