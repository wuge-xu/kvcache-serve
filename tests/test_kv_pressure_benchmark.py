import argparse
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_DIR = (
    PROJECT_ROOT
    / "benchmark"
)

RUNNER_PATH = (
    BENCHMARK_DIR
    / "run_kv_pressure_benchmark.py"
)


if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(
        0,
        str(BENCHMARK_DIR),
    )


def load_runner_module():
    module_name = (
        "kvcache_kv_pressure_benchmark_test_module"
    )

    spec = importlib.util.spec_from_file_location(
        module_name,
        RUNNER_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "failed to load KV pressure benchmark"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[module_name] = module

    spec.loader.exec_module(module)

    return module


runner = load_runner_module()


def make_args(
    **overrides,
):
    values = {
        "concurrency": 4,
        "max_tokens": 256,
        "min_tokens": 256,
        "request_timeout": 120.0,
        "metrics_interval": 0.05,
        "metrics_timeout": 2.0,
        "pre_sample_seconds": 0.5,
        "post_sample_seconds": 0.5,
        "boundary_threshold": 0.97,
        "kv_capacity_tokens": 142544,
        "kv_block_size": 16,
    }

    values.update(
        overrides
    )

    return argparse.Namespace(
        **values
    )


def make_sample(
    *,
    elapsed_seconds,
    kv,
    running,
    waiting,
    capacity,
    deferred,
    preemptions,
    prefix_queries=0,
    prefix_hits=0,
):
    return runner.VLLMMetricsSample(
        timestamp_unix=(
            1000.0
            + elapsed_seconds
        ),
        elapsed_seconds=(
            elapsed_seconds
        ),
        kv_cache_usage_perc=kv,
        num_requests_running=running,
        num_requests_waiting=waiting,
        waiting_capacity=capacity,
        waiting_deferred=deferred,
        num_preemptions_total=(
            preemptions
        ),
        prefix_cache_queries_total=(
            prefix_queries
        ),
        prefix_cache_hits_total=(
            prefix_hits
        ),
    )


class WorkloadTests(
    unittest.TestCase
):
    def test_loads_workload_and_metadata(
        self,
    ):
        payload = {
            "metadata": {
                "schema_version": "1.0",
                "target_prompt_tokens": 7680,
                "prompt_count": 2,
            },
            "prompts": [
                "prompt-a",
                "prompt-b",
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = (
                Path(tmp)
                / "workload.json"
            )

            path.write_text(
                json.dumps(payload),
                encoding="utf-8",
            )

            prompts, metadata = (
                runner.load_workload(
                    path
                )
            )

        self.assertEqual(
            prompts,
            [
                "prompt-a",
                "prompt-b",
            ],
        )

        self.assertEqual(
            metadata[
                "target_prompt_tokens"
            ],
            7680,
        )

    def test_rejects_empty_workload(
        self,
    ):
        payload = {
            "metadata": {},
            "prompts": [],
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = (
                Path(tmp)
                / "workload.json"
            )

            path.write_text(
                json.dumps(payload),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "contains no prompts",
            ):
                runner.load_workload(
                    path
                )

    def test_requires_enough_unique_prompts(
        self,
    ):
        args = make_args(
            concurrency=4,
        )

        with self.assertRaisesRegex(
            ValueError,
            "at least 4 unique prompts",
        ):
            runner.validate_args(
                args,
                [
                    "a",
                    "b",
                    "c",
                ],
            )


class ArgumentValidationTests(
    unittest.TestCase
):
    def test_rejects_invalid_concurrency(
        self,
    ):
        args = make_args(
            concurrency=0,
        )

        with self.assertRaisesRegex(
            ValueError,
            "concurrency must be positive",
        ):
            runner.validate_args(
                args,
                ["prompt"],
            )

    def test_rejects_min_tokens_above_max(
        self,
    ):
        args = make_args(
            concurrency=1,
            max_tokens=64,
            min_tokens=65,
        )

        with self.assertRaisesRegex(
            ValueError,
            "min-tokens must not exceed",
        ):
            runner.validate_args(
                args,
                ["prompt"],
            )

    def test_rejects_invalid_boundary_threshold(
        self,
    ):
        args = make_args(
            concurrency=1,
            boundary_threshold=1.1,
        )

        with self.assertRaisesRegex(
            ValueError,
            "between 0 and 1",
        ):
            runner.validate_args(
                args,
                ["prompt"],
            )


class CapacityAnalysisTests(
    unittest.TestCase
):
    def test_c17_is_below_capacity(
        self,
    ):
        summary = (
            runner.build_theoretical_capacity_summary(
                concurrency=17,
                prompt_tokens=7680,
                max_tokens=256,
                kv_capacity_tokens=142544,
                kv_block_size=16,
            )
        )

        self.assertEqual(
            summary[
                "max_sequence_tokens_per_request"
            ],
            7936,
        )

        self.assertEqual(
            summary[
                "blocks_per_request"
            ],
            496,
        )

        self.assertEqual(
            summary[
                "total_required_blocks"
            ],
            8432,
        )

        self.assertEqual(
            summary[
                "capacity_blocks"
            ],
            8909,
        )

        self.assertEqual(
            summary[
                "capacity_exceeded_by_tokens"
            ],
            0,
        )

        self.assertEqual(
            summary[
                "capacity_exceeded_by_blocks"
            ],
            0,
        )

        self.assertAlmostEqual(
            summary[
                "theoretical_kv_usage_percent"
            ],
            94.6459,
            places=4,
        )

    def test_c18_crosses_capacity_by_19_blocks(
        self,
    ):
        summary = (
            runner.build_theoretical_capacity_summary(
                concurrency=18,
                prompt_tokens=7680,
                max_tokens=256,
                kv_capacity_tokens=142544,
                kv_block_size=16,
            )
        )

        self.assertEqual(
            summary[
                "total_max_sequence_tokens"
            ],
            142848,
        )

        self.assertEqual(
            summary[
                "total_required_blocks"
            ],
            8928,
        )

        self.assertEqual(
            summary[
                "capacity_blocks"
            ],
            8909,
        )

        self.assertEqual(
            summary[
                "capacity_exceeded_by_tokens"
            ],
            304,
        )

        self.assertEqual(
            summary[
                "capacity_exceeded_by_blocks"
            ],
            19,
        )

        self.assertAlmostEqual(
            summary[
                "theoretical_kv_usage_percent"
            ],
            100.2133,
            places=4,
        )

    def test_capacity_summary_without_capacity_is_explicit(
        self,
    ):
        summary = (
            runner.build_theoretical_capacity_summary(
                concurrency=4,
                prompt_tokens=7680,
                max_tokens=256,
                kv_capacity_tokens=None,
                kv_block_size=16,
            )
        )

        self.assertTrue(
            summary["available"]
        )

        self.assertIsNone(
            summary[
                "kv_capacity_tokens"
            ]
        )

        self.assertIsNone(
            summary[
                "theoretical_kv_usage_percent"
            ]
        )


class BoundaryAnalysisTests(
    unittest.TestCase
):
    def test_extracts_c18_boundary_samples(
        self,
    ):
        samples = [
            make_sample(
                elapsed_seconds=0.0,
                kv=0.9466,
                running=17,
                waiting=0,
                capacity=0,
                deferred=0,
                preemptions=0,
            ),
            make_sample(
                elapsed_seconds=1.0,
                kv=0.999326,
                running=18,
                waiting=0,
                capacity=0,
                deferred=0,
                preemptions=0,
            ),
            make_sample(
                elapsed_seconds=2.0,
                kv=0.944656,
                running=17,
                waiting=1,
                capacity=1,
                deferred=0,
                preemptions=1,
            ),
        ]

        boundary = (
            runner.build_boundary_samples(
                samples,
                threshold=0.97,
            )
        )

        self.assertEqual(
            len(boundary),
            2,
        )

        self.assertEqual(
            boundary[0][
                "num_requests_running"
            ],
            18,
        )

        self.assertAlmostEqual(
            boundary[0][
                "kv_cache_usage_perc"
            ],
            0.999326,
        )

        self.assertEqual(
            boundary[1][
                "num_requests_waiting"
            ],
            1,
        )

        self.assertEqual(
            boundary[1][
                "waiting_capacity"
            ],
            1,
        )

        self.assertEqual(
            boundary[1][
                "num_preemptions_total"
            ],
            1,
        )

    def test_waiting_is_kept_below_kv_threshold(
        self,
    ):
        samples = [
            make_sample(
                elapsed_seconds=0.0,
                kv=0.30,
                running=6,
                waiting=2,
                capacity=2,
                deferred=0,
                preemptions=0,
            )
        ]

        boundary = (
            runner.build_boundary_samples(
                samples,
                threshold=0.97,
            )
        )

        self.assertEqual(
            len(boundary),
            1,
        )

        self.assertEqual(
            boundary[0][
                "num_requests_waiting"
            ],
            2,
        )


class ClientSummaryTests(
    unittest.TestCase
):
    def test_summarizes_client_results(
        self,
    ):
        results = [
            {
                "success": True,
                "request_index": 0,
                "prompt_tokens": 7680,
                "completion_tokens": 256,
                "ttft_ms": 100.0,
                "e2e_ms": 1000.0,
                "client_tpot_ms": 3.5,
                "avg_chunk_itl_ms": 3.0,
            },
            {
                "success": True,
                "request_index": 1,
                "prompt_tokens": 7680,
                "completion_tokens": 256,
                "ttft_ms": 200.0,
                "e2e_ms": 1200.0,
                "client_tpot_ms": 4.0,
                "avg_chunk_itl_ms": 3.5,
            },
        ]

        summary = (
            runner.summarize_client_results(
                results,
                elapsed_seconds=2.0,
                expected_prompt_tokens=7680,
            )
        )

        self.assertEqual(
            summary[
                "request_count"
            ],
            2,
        )

        self.assertEqual(
            summary[
                "success_count"
            ],
            2,
        )

        self.assertEqual(
            summary[
                "total_prompt_tokens"
            ],
            15360,
        )

        self.assertEqual(
            summary[
                "total_completion_tokens"
            ],
            512,
        )

        self.assertEqual(
            summary[
                "prompt_token_values"
            ],
            [7680],
        )

        self.assertEqual(
            summary[
                "completion_token_values"
            ],
            [256],
        )

        self.assertEqual(
            summary[
                "prompt_token_mismatches"
            ],
            [],
        )

        self.assertEqual(
            summary[
                "avg_ttft_ms"
            ],
            150.0,
        )

    def test_reports_prompt_token_mismatch(
        self,
    ):
        results = [
            {
                "success": True,
                "request_index": 0,
                "prompt_tokens": 7679,
                "completion_tokens": 256,
                "ttft_ms": 100.0,
                "e2e_ms": 1000.0,
                "client_tpot_ms": 3.5,
                "avg_chunk_itl_ms": 3.0,
            }
        ]

        summary = (
            runner.summarize_client_results(
                results,
                elapsed_seconds=1.0,
                expected_prompt_tokens=7680,
            )
        )

        self.assertEqual(
            summary[
                "prompt_token_mismatches"
            ],
            [
                {
                    "request_index": 0,
                    "expected": 7680,
                    "actual": 7679,
                }
            ],
        )


class PressureBatchTests(
    unittest.TestCase
):
    def test_runs_one_unique_prompt_per_worker(
        self,
    ):
        prompts = [
            "prompt-0",
            "prompt-1",
            "prompt-2",
            "prompt-3",
        ]

        def fake_send_stream_request(
            *,
            base_url,
            model,
            prompt,
            max_tokens,
            request_timeout,
            request_index,
            min_tokens,
            ignore_eos,
            temperature,
            enable_thinking,
        ):
            return {
                "success": True,
                "request_index": (
                    request_index
                ),
                "prompt": prompt,
                "prompt_tokens": 7680,
                "completion_tokens": 256,
                "total_tokens": 7936,
                "ttft_ms": 100.0,
                "e2e_ms": 1000.0,
                "client_tpot_ms": 3.5,
                "avg_chunk_itl_ms": 3.0,
            }

        with patch.object(
            runner,
            "send_stream_request",
            side_effect=(
                fake_send_stream_request
            ),
        ) as send_mock:
            results, elapsed = (
                runner.run_pressure_batch(
                    base_url=(
                        "http://127.0.0.1:8000"
                    ),
                    model="Qwen-Test",
                    prompts=prompts,
                    concurrency=4,
                    max_tokens=256,
                    min_tokens=256,
                    ignore_eos=True,
                    request_timeout=120.0,
                )
            )

        self.assertEqual(
            len(results),
            4,
        )

        self.assertGreaterEqual(
            elapsed,
            0.0,
        )

        self.assertEqual(
            [
                result[
                    "request_index"
                ]
                for result
                in results
            ],
            [
                0,
                1,
                2,
                3,
            ],
        )

        self.assertEqual(
            {
                result["prompt"]
                for result
                in results
            },
            set(prompts),
        )

        self.assertEqual(
            send_mock.call_count,
            4,
        )

        for call in (
            send_mock.call_args_list
        ):
            self.assertEqual(
                call.kwargs[
                    "max_tokens"
                ],
                256,
            )

            self.assertEqual(
                call.kwargs[
                    "min_tokens"
                ],
                256,
            )

            self.assertTrue(
                call.kwargs[
                    "ignore_eos"
                ]
            )

            self.assertEqual(
                call.kwargs[
                    "temperature"
                ],
                0.0,
            )

            self.assertFalse(
                call.kwargs[
                    "enable_thinking"
                ]
            )


if __name__ == "__main__":
    unittest.main()
