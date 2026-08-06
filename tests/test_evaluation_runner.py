import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from evaluation.models import (
    EvaluationDataset,
    EvaluationExpectation,
    EvaluationResult,
    EvaluationRunMetadata,
    EvaluationSample,
    EvaluationTaskType,
    InformationPosition,
    QualityScore,
    SystemMetrics,
)
from evaluation.runner import (
    build_chat_payload,
    build_run_summary,
    create_run_id,
    load_dataset,
    make_http_sender,
    run_evaluation,
    save_run_output,
    send_chat_request,
    validate_run_matches_dataset,
)


def build_sample(
    sample_id: str = "needle-001",
    *,
    required_instruction: bool = False,
) -> EvaluationSample:
    expectation = EvaluationExpectation(
        reference_answer="BLUE-731",
        required_keywords=["BLUE-731"],
        required_instructions=(
            ["只输出验证码"]
            if required_instruction
            else []
        ),
    )

    return EvaluationSample(
        sample_id=sample_id,
        task_type=(
            EvaluationTaskType.NEEDLE_IN_A_HAYSTACK
        ),
        prompt=(
            "长上下文中隐藏的验证码是 BLUE-731。"
            "请回答验证码。"
        ),
        expectation=expectation,
        information_position=InformationPosition.MIDDLE,
        tags=["needle", "smoke"],
    )


def build_dataset(
    *,
    samples: list[EvaluationSample] | None = None,
) -> EvaluationDataset:
    return EvaluationDataset(
        dataset_name="needle-smoke",
        dataset_version="1.0",
        description="Needle evaluation smoke dataset",
        samples=(
            samples
            if samples is not None
            else [build_sample()]
        ),
    )


def build_run(
    *,
    repeat: int = 1,
    dataset_name: str = "needle-smoke",
    dataset_version: str = "1.0",
) -> EvaluationRunMetadata:
    return EvaluationRunMetadata(
        run_id="run-001",
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        model="local-llm",
        max_tokens=8,
        kv_policy="sliding_window",
        kv_policy_config={
            "window_size": 16,
        },
        repeat=repeat,
    )


def build_response(
    *,
    answer: str = "BLUE-731",
    request_id: str = "request-001",
) -> dict[str, object]:
    return {
        "request_id": request_id,
        "answer": answer,
        "model": "local-llm",
        "backend": "fake",
        "device": "cpu",
        "prompt_tokens": 32,
        "completion_tokens": 8,
        "total_tokens": 40,
        "latency_ms": 20.5,
        "prefill_ms": 5.0,
        "decode_ms": 15.5,
        "ttft_ms": 5.5,
        "avg_itl_ms": 2.0,
        "tokens_per_second": 500.0,
        "kv_cache_tokens": 16,
        "kv_cache_memory_bytes": 512,
        "kv_cache_memory_mb": 0.000488,
        "kv_policy": "sliding_window",
        "kv_policy_applied_count": 8,
        "kv_policy_tokens_before": 17,
        "kv_policy_tokens_after": 16,
        "kv_policy_evicted_tokens": 24,
    }


def build_metrics() -> SystemMetrics:
    return SystemMetrics(
        prompt_tokens=32,
        completion_tokens=8,
        total_tokens=40,
        latency_ms=20.5,
        prefill_ms=5.0,
        decode_ms=15.5,
        ttft_ms=5.5,
        avg_itl_ms=2.0,
        tokens_per_second=500.0,
        kv_cache_tokens=16,
        kv_cache_memory_bytes=512,
        kv_cache_memory_mb=0.000488,
    )


def build_result(
    *,
    sample_id: str,
    success: bool,
    passed: bool = False,
) -> EvaluationResult:
    if not success:
        return EvaluationResult(
            run_id="run-001",
            sample_id=sample_id,
            task_type=(
                EvaluationTaskType
                .NEEDLE_IN_A_HAYSTACK
            ),
            success=False,
            model="local-llm",
            kv_policy="full",
            error="request failed",
        )

    score = 1.0 if passed else 0.0

    return EvaluationResult(
        run_id="run-001",
        sample_id=sample_id,
        task_type=(
            EvaluationTaskType
            .NEEDLE_IN_A_HAYSTACK
        ),
        success=True,
        answer=(
            "BLUE-731"
            if passed
            else "UNKNOWN"
        ),
        model="local-llm",
        backend="fake",
        device="cpu",
        kv_policy="full",
        quality=QualityScore(
            exact_match=score,
            overall_score=score,
            passed=passed,
        ),
        system_metrics=build_metrics(),
    )


class RunIdTests(unittest.TestCase):
    def test_creates_normalized_run_id(
        self,
    ) -> None:
        run_id = create_run_id(
            "Needle Smoke"
        )

        self.assertRegex(
            run_id,
            r"^needle-smoke-[0-9a-f]{12}$",
        )

    def test_creates_unique_run_ids(
        self,
    ) -> None:
        first = create_run_id()
        second = create_run_id()

        self.assertNotEqual(first, second)


class DatasetFileTests(unittest.TestCase):
    def test_loads_valid_dataset(
        self,
    ) -> None:
        dataset = build_dataset()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.json"
            path.write_text(
                dataset.model_dump_json(indent=2),
                encoding="utf-8",
            )

            loaded = load_dataset(path)

        self.assertEqual(
            loaded.dataset_name,
            "needle-smoke",
        )
        self.assertEqual(
            loaded.samples[0].sample_id,
            "needle-001",
        )

    def test_rejects_missing_dataset(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "evaluation dataset not found",
        ):
            load_dataset(
                "/tmp/does-not-exist-evaluation.json"
            )

    def test_rejects_invalid_json(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(
                '{"dataset_name":',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "not valid JSON",
            ):
                load_dataset(path)

    def test_rejects_non_object_root(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid-root.json"
            path.write_text(
                "[]",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "root must be a JSON object",
            ):
                load_dataset(path)


class ChatPayloadTests(unittest.TestCase):
    def test_builds_existing_chat_contract(
        self,
    ) -> None:
        payload = build_chat_payload(
            build_sample(),
            build_run(),
        )

        self.assertEqual(
            payload["model"],
            "local-llm",
        )
        self.assertEqual(
            payload["max_tokens"],
            8,
        )
        self.assertEqual(
            payload["kv_policy"],
            "sliding_window",
        )
        self.assertEqual(
            payload["kv_policy_config"],
            {"window_size": 16},
        )


class HttpSenderTests(unittest.TestCase):
    @patch("evaluation.runner.requests.post")
    def test_returns_successful_json_object(
        self,
        post: Mock,
    ) -> None:
        response = Mock()
        response.status_code = 200
        response.json.return_value = build_response()
        post.return_value = response

        result = send_chat_request(
            "http://localhost:18000",
            build_sample(),
            build_run(),
            timeout_seconds=10,
        )

        self.assertEqual(
            result["answer"],
            "BLUE-731",
        )

        post.assert_called_once()
        call = post.call_args

        self.assertEqual(
            call.args[0],
            "http://localhost:18000/chat",
        )
        self.assertEqual(
            call.kwargs["timeout"],
            10,
        )

    @patch("evaluation.runner.requests.post")
    def test_rejects_non_200_response(
        self,
        post: Mock,
    ) -> None:
        response = Mock()
        response.status_code = 500
        response.text = "backend failed"
        post.return_value = response

        with self.assertRaisesRegex(
            RuntimeError,
            "status 500",
        ):
            send_chat_request(
                "http://localhost:18000",
                build_sample(),
                build_run(),
            )

    @patch("evaluation.runner.requests.post")
    def test_wraps_request_exception(
        self,
        post: Mock,
    ) -> None:
        post.side_effect = (
            requests.ConnectionError(
                "connection refused"
            )
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "chat request failed",
        ):
            send_chat_request(
                "http://localhost:18000",
                build_sample(),
                build_run(),
            )

    @patch("evaluation.runner.requests.post")
    def test_rejects_non_object_response(
        self,
        post: Mock,
    ) -> None:
        response = Mock()
        response.status_code = 200
        response.json.return_value = []
        post.return_value = response

        with self.assertRaisesRegex(
            RuntimeError,
            "root must be a JSON object",
        ):
            send_chat_request(
                "http://localhost:18000",
                build_sample(),
                build_run(),
            )

    @patch("evaluation.runner.send_chat_request")
    def test_http_sender_forwards_configuration(
        self,
        send: Mock,
    ) -> None:
        send.return_value = build_response()

        sender = make_http_sender(
            "http://localhost:18000/",
            timeout_seconds=30,
        )

        result = sender(
            build_sample(),
            build_run(),
        )

        self.assertEqual(
            result["answer"],
            "BLUE-731",
        )

        send.assert_called_once()
        self.assertEqual(
            send.call_args.kwargs["timeout_seconds"],
            30,
        )


class SummaryTests(unittest.TestCase):
    def test_aggregates_success_failure_and_quality(
        self,
    ) -> None:
        results = [
            build_result(
                sample_id="sample-001",
                success=True,
                passed=True,
            ),
            build_result(
                sample_id="sample-002",
                success=True,
                passed=False,
            ),
            build_result(
                sample_id="sample-003",
                success=False,
            ),
        ]

        summary = build_run_summary(results)

        self.assertEqual(summary.sample_count, 3)
        self.assertEqual(summary.success_count, 2)
        self.assertEqual(summary.error_count, 1)
        self.assertEqual(summary.passed_count, 1)
        self.assertEqual(summary.pass_rate, 0.333333)
        self.assertEqual(
            summary.average_overall_score,
            0.5,
        )


class RunValidationTests(unittest.TestCase):
    def test_accepts_matching_dataset_metadata(
        self,
    ) -> None:
        validate_run_matches_dataset(
            build_dataset(),
            build_run(),
        )

    def test_rejects_dataset_name_mismatch(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "dataset_name does not match",
        ):
            validate_run_matches_dataset(
                build_dataset(),
                build_run(
                    dataset_name="other-dataset"
                ),
            )

    def test_rejects_dataset_version_mismatch(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "dataset_version does not match",
        ):
            validate_run_matches_dataset(
                build_dataset(),
                build_run(
                    dataset_version="2.0"
                ),
            )


class EvaluationExecutionTests(unittest.TestCase):
    def test_executes_every_sample_and_repeat(
        self,
    ) -> None:
        dataset = build_dataset(
            samples=[
                build_sample("needle-001"),
                build_sample("needle-002"),
            ]
        )
        run = build_run(repeat=2)
        calls: list[str] = []

        def sender(sample, run_metadata):
            calls.append(sample.sample_id)

            return build_response(
                request_id=(
                    f"request-{len(calls)}"
                )
            )

        output = run_evaluation(
            dataset,
            run,
            sender,
        )

        self.assertEqual(
            calls,
            [
                "needle-001",
                "needle-002",
                "needle-001",
                "needle-002",
            ],
        )
        self.assertEqual(
            output.summary.sample_count,
            4,
        )
        self.assertEqual(
            output.summary.success_count,
            4,
        )
        self.assertEqual(
            output.summary.passed_count,
            4,
        )

        repeat_indexes = [
            result.metadata["repeat_index"]
            for result in output.results
        ]

        self.assertEqual(
            repeat_indexes,
            [1, 1, 2, 2],
        )

    def test_preserves_failed_sample_and_continues(
        self,
    ) -> None:
        dataset = build_dataset(
            samples=[
                build_sample("needle-001"),
                build_sample("needle-002"),
            ]
        )

        def sender(sample, run_metadata):
            if sample.sample_id == "needle-001":
                raise RuntimeError(
                    "simulated backend failure"
                )

            return build_response()

        output = run_evaluation(
            dataset,
            build_run(),
            sender,
        )

        self.assertEqual(
            output.summary.sample_count,
            2,
        )
        self.assertEqual(
            output.summary.success_count,
            1,
        )
        self.assertEqual(
            output.summary.error_count,
            1,
        )
        self.assertFalse(
            output.results[0].success
        )
        self.assertIn(
            "simulated backend failure",
            output.results[0].error or "",
        )
        self.assertTrue(
            output.results[1].success
        )

    def test_scores_instruction_judgments(
        self,
    ) -> None:
        dataset = build_dataset(
            samples=[
                build_sample(
                    required_instruction=True
                )
            ]
        )

        def sender(sample, run_metadata):
            return build_response()

        def judge(sample, answer):
            return {
                "只输出验证码": True,
            }

        output = run_evaluation(
            dataset,
            build_run(),
            sender,
            instruction_judge=judge,
        )

        quality = output.results[0].quality

        self.assertIsNotNone(quality)
        self.assertEqual(
            quality.instruction_following_rate,
            1.0,
        )
        self.assertTrue(quality.passed)

    def test_missing_instruction_judge_becomes_failure(
        self,
    ) -> None:
        dataset = build_dataset(
            samples=[
                build_sample(
                    required_instruction=True
                )
            ]
        )

        output = run_evaluation(
            dataset,
            build_run(),
            lambda sample, run: build_response(),
        )

        self.assertEqual(
            output.summary.success_count,
            0,
        )
        self.assertEqual(
            output.summary.error_count,
            1,
        )
        self.assertIn(
            "instruction_results are required",
            output.results[0].error or "",
        )

    def test_rejects_invalid_pass_threshold(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "pass_threshold must be between 0 and 1",
        ):
            run_evaluation(
                build_dataset(),
                build_run(),
                lambda sample, run: build_response(),
                pass_threshold=-0.1,
            )


class RunOutputFileTests(unittest.TestCase):
    def test_saves_valid_utf8_json_with_final_newline(
        self,
    ) -> None:
        output = run_evaluation(
            build_dataset(),
            build_run(),
            lambda sample, run: build_response(),
        )

        with tempfile.TemporaryDirectory() as directory:
            path = (
                Path(directory)
                / "nested"
                / "result.json"
            )

            saved_path = save_run_output(
                path,
                output,
            )

            raw_text = saved_path.read_text(
                encoding="utf-8"
            )
            parsed = json.loads(raw_text)

        self.assertTrue(
            raw_text.endswith("\n")
        )
        self.assertEqual(
            parsed["summary"]["sample_count"],
            1,
        )
        self.assertEqual(
            parsed["results"][0]["answer"],
            "BLUE-731",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)