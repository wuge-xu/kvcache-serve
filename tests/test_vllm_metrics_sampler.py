import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SAMPLER_PATH = (
    PROJECT_ROOT
    / "benchmark"
    / "vllm_metrics_sampler.py"
)


def load_sampler_module():
    module_name = (
        "kvcache_vllm_metrics_sampler_test_module"
    )

    spec = importlib.util.spec_from_file_location(
        module_name,
        SAMPLER_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "failed to load vLLM metrics sampler"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[module_name] = module

    spec.loader.exec_module(module)

    return module


sampler = load_sampler_module()


def make_metrics_text(
    *,
    kv=0.0,
    running=0.0,
    waiting=0.0,
    capacity=0.0,
    deferred=0.0,
    preemptions=0.0,
    prefix_queries=0.0,
    prefix_hits=0.0,
):
    return "\n".join(
        [
            "# HELP vllm:kv_cache_usage_perc KV usage",
            "# TYPE vllm:kv_cache_usage_perc gauge",
            (
                'vllm:kv_cache_usage_perc{'
                'engine="0",'
                'model_name="Qwen3-1.7B"} '
                f"{kv}"
            ),
            (
                'vllm:num_requests_running{'
                'engine="0",'
                'model_name="Qwen3-1.7B"} '
                f"{running}"
            ),
            (
                'vllm:num_requests_waiting{'
                'engine="0",'
                'model_name="Qwen3-1.7B"} '
                f"{waiting}"
            ),
            (
                'vllm:num_requests_waiting_by_reason{'
                'engine="0",'
                'model_name="Qwen3-1.7B",'
                'reason="capacity"} '
                f"{capacity}"
            ),
            (
                'vllm:num_requests_waiting_by_reason{'
                'engine="0",'
                'model_name="Qwen3-1.7B",'
                'reason="deferred"} '
                f"{deferred}"
            ),
            (
                'vllm:num_preemptions_total{'
                'engine="0",'
                'model_name="Qwen3-1.7B"} '
                f"{preemptions}"
            ),
            (
                'vllm:prefix_cache_queries_total{'
                'engine="0",'
                'model_name="Qwen3-1.7B"} '
                f"{prefix_queries}"
            ),
            (
                'vllm:prefix_cache_hits_total{'
                'engine="0",'
                'model_name="Qwen3-1.7B"} '
                f"{prefix_hits}"
            ),
        ]
    )


class MetricsParsingTests(
    unittest.TestCase
):
    def test_parses_vllm_metrics(
        self,
    ):
        text = make_metrics_text(
            kv=0.9993264481365065,
            running=18,
            waiting=1,
            capacity=1,
            deferred=0,
            preemptions=1,
            prefix_queries=120,
            prefix_hits=5,
        )

        sample = (
            sampler.parse_vllm_metrics(
                text,
                timestamp_unix=1000.0,
                elapsed_seconds=2.5,
            )
        )

        self.assertEqual(
            sample.timestamp_unix,
            1000.0,
        )

        self.assertEqual(
            sample.elapsed_seconds,
            2.5,
        )

        self.assertAlmostEqual(
            sample.kv_cache_usage_perc,
            0.9993264481365065,
        )

        self.assertEqual(
            sample.num_requests_running,
            18.0,
        )

        self.assertEqual(
            sample.num_requests_waiting,
            1.0,
        )

        self.assertEqual(
            sample.waiting_capacity,
            1.0,
        )

        self.assertEqual(
            sample.waiting_deferred,
            0.0,
        )

        self.assertEqual(
            sample.num_preemptions_total,
            1.0,
        )

        self.assertEqual(
            sample.prefix_cache_queries_total,
            120.0,
        )

        self.assertEqual(
            sample.prefix_cache_hits_total,
            5.0,
        )

    def test_filters_waiting_reason_labels(
        self,
    ):
        text = "\n".join(
            [
                (
                    'vllm:num_requests_waiting_by_reason{'
                    'reason="capacity"} 3'
                ),
                (
                    'vllm:num_requests_waiting_by_reason{'
                    'reason="deferred"} 2'
                ),
            ]
        )

        sample = (
            sampler.parse_vllm_metrics(
                text,
                timestamp_unix=1.0,
                elapsed_seconds=0.0,
            )
        )

        self.assertEqual(
            sample.waiting_capacity,
            3.0,
        )

        self.assertEqual(
            sample.waiting_deferred,
            2.0,
        )

    def test_ignores_comments_and_bad_values(
        self,
    ):
        text = "\n".join(
            [
                (
                    "# vllm:kv_cache_usage_perc "
                    "should not be parsed"
                ),
                (
                    'vllm:kv_cache_usage_perc{'
                    'engine="0"} not-a-number'
                ),
            ]
        )

        sample = (
            sampler.parse_vllm_metrics(
                text,
                timestamp_unix=1.0,
                elapsed_seconds=0.0,
            )
        )

        self.assertIsNone(
            sample.kv_cache_usage_perc
        )

    def test_sample_serializes_to_dict(
        self,
    ):
        sample = sampler.VLLMMetricsSample(
            timestamp_unix=1.0,
            elapsed_seconds=0.5,
            kv_cache_usage_perc=0.5,
            num_requests_running=4,
            num_requests_waiting=0,
            waiting_capacity=0,
            waiting_deferred=0,
            num_preemptions_total=0,
            prefix_cache_queries_total=10,
            prefix_cache_hits_total=1,
        )

        payload = sample.to_dict()

        self.assertEqual(
            payload["kv_cache_usage_perc"],
            0.5,
        )

        self.assertEqual(
            payload["num_requests_running"],
            4,
        )


class MetricsSummaryTests(
    unittest.TestCase
):
    def test_summarizes_c18_boundary(
        self,
    ):
        samples = [
            sampler.parse_vllm_metrics(
                make_metrics_text(
                    kv=0.9465648854961832,
                    running=17,
                    waiting=0,
                    capacity=0,
                    deferred=0,
                    preemptions=0,
                    prefix_queries=100,
                    prefix_hits=5,
                ),
                timestamp_unix=1000.0,
                elapsed_seconds=0.0,
            ),
            sampler.parse_vllm_metrics(
                make_metrics_text(
                    kv=0.9993264481365065,
                    running=18,
                    waiting=0,
                    capacity=0,
                    deferred=0,
                    preemptions=0,
                    prefix_queries=118,
                    prefix_hits=5,
                ),
                timestamp_unix=1000.1,
                elapsed_seconds=0.1,
            ),
            sampler.parse_vllm_metrics(
                make_metrics_text(
                    kv=0.9446564885496184,
                    running=17,
                    waiting=1,
                    capacity=1,
                    deferred=0,
                    preemptions=1,
                    prefix_queries=120,
                    prefix_hits=5,
                ),
                timestamp_unix=1000.2,
                elapsed_seconds=0.2,
            ),
        ]

        summary = (
            sampler.summarize_metric_samples(
                samples
            )
        )

        self.assertEqual(
            summary["sample_count"],
            3,
        )

        self.assertEqual(
            summary["duration_seconds"],
            0.2,
        )

        self.assertAlmostEqual(
            summary[
                "peak_kv_cache_usage_perc"
            ],
            0.9993264481365065,
        )

        self.assertEqual(
            summary[
                "peak_kv_cache_usage_percent"
            ],
            99.9326,
        )

        self.assertEqual(
            summary[
                "peak_num_requests_running"
            ],
            18.0,
        )

        self.assertEqual(
            summary[
                "peak_num_requests_waiting"
            ],
            1.0,
        )

        self.assertEqual(
            summary[
                "peak_waiting_capacity"
            ],
            1.0,
        )

        self.assertEqual(
            summary[
                "peak_waiting_deferred"
            ],
            0.0,
        )

        self.assertEqual(
            summary[
                "preemptions"
            ][
                "delta"
            ],
            1.0,
        )

        self.assertEqual(
            summary[
                "prefix_cache_queries"
            ][
                "delta"
            ],
            20.0,
        )

        self.assertEqual(
            summary[
                "prefix_cache_hits"
            ][
                "delta"
            ],
            0.0,
        )

        self.assertEqual(
            summary[
                "prefix_cache_hit_rate_delta"
            ],
            0.0,
        )

    def test_empty_summary_is_explicit(
        self,
    ):
        summary = (
            sampler.summarize_metric_samples(
                []
            )
        )

        self.assertEqual(
            summary["sample_count"],
            0,
        )

        self.assertIsNone(
            summary[
                "peak_kv_cache_usage_percent"
            ]
        )

        self.assertIsNone(
            summary[
                "preemptions"
            ][
                "delta"
            ]
        )


class FetchMetricsTests(
    unittest.TestCase
):
    def test_fetches_metrics_endpoint(
        self,
    ):
        response = Mock()

        response.text = (
            make_metrics_text(
                kv=0.25,
                running=4,
            )
        )

        response.raise_for_status.return_value = (
            None
        )

        with patch.object(
            sampler.requests,
            "get",
            return_value=response,
        ) as get_mock:
            with patch.object(
                sampler.time,
                "time",
                return_value=1234.5,
            ):
                sample = (
                    sampler.fetch_vllm_metrics(
                        base_url=(
                            "http://127.0.0.1:8000/"
                        ),
                        request_timeout=3.0,
                        elapsed_seconds=1.25,
                    )
                )

        get_mock.assert_called_once_with(
            (
                "http://127.0.0.1:8000"
                "/metrics"
            ),
            timeout=3.0,
        )

        self.assertEqual(
            sample.timestamp_unix,
            1234.5,
        )

        self.assertEqual(
            sample.elapsed_seconds,
            1.25,
        )

        self.assertEqual(
            sample.kv_cache_usage_perc,
            0.25,
        )

        self.assertEqual(
            sample.num_requests_running,
            4.0,
        )

    def test_rejects_non_positive_timeout(
        self,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "request_timeout must be positive",
        ):
            sampler.fetch_vllm_metrics(
                base_url=(
                    "http://127.0.0.1:8000"
                ),
                request_timeout=0,
            )


class SamplerConfigurationTests(
    unittest.TestCase
):
    def test_rejects_non_positive_interval(
        self,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "interval_seconds must be positive",
        ):
            sampler.VLLMMetricsSampler(
                base_url=(
                    "http://127.0.0.1:8000"
                ),
                interval_seconds=0,
            )

    def test_rejects_non_positive_sampler_timeout(
        self,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "request_timeout must be positive",
        ):
            sampler.VLLMMetricsSampler(
                base_url=(
                    "http://127.0.0.1:8000"
                ),
                request_timeout=0,
            )


if __name__ == "__main__":
    unittest.main()
