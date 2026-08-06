import unittest
from datetime import datetime, timezone

from pydantic import ValidationError

from evaluation.models import (
    EvaluationDataset,
    EvaluationExpectation,
    EvaluationResult,
    EvaluationRunMetadata,
    EvaluationRunOutput,
    EvaluationRunSummary,
    EvaluationSample,
    EvaluationTaskType,
    InformationPosition,
    QualityScore,
    SystemMetrics,
)


def build_expectation() -> EvaluationExpectation:
    return EvaluationExpectation(
        reference_answer="BLUE-731",
        required_keywords=["BLUE-731"],
        forbidden_keywords=["UNKNOWN"],
    )


def build_sample(
    sample_id: str = "needle-001",
) -> EvaluationSample:
    return EvaluationSample(
        sample_id=sample_id,
        task_type=(
            EvaluationTaskType.NEEDLE_IN_A_HAYSTACK
        ),
        prompt=(
            "长上下文内容。"
            "验证码是 BLUE-731。"
            "请回答验证码。"
        ),
        expectation=build_expectation(),
        information_position=InformationPosition.MIDDLE,
        tags=["smoke", "needle"],
    )


def build_system_metrics() -> SystemMetrics:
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
        kv_policy_applied_count=8,
        kv_policy_tokens_before=17,
        kv_policy_tokens_after=16,
        kv_policy_evicted_tokens=24,
        client_elapsed_ms=22.0,
    )


def build_quality_score(
    passed: bool = True,
) -> QualityScore:
    return QualityScore(
        exact_match=1.0 if passed else 0.0,
        keyword_recall=1.0 if passed else 0.0,
        overall_score=1.0 if passed else 0.0,
        passed=passed,
        matched_keywords=(
            ["BLUE-731"]
            if passed
            else []
        ),
        missing_keywords=(
            []
            if passed
            else ["BLUE-731"]
        ),
        failure_reasons=(
            []
            if passed
            else ["required keyword was not found"]
        ),
    )


def build_success_result(
    sample_id: str = "needle-001",
    passed: bool = True,
) -> EvaluationResult:
    return EvaluationResult(
        run_id="run-001",
        sample_id=sample_id,
        task_type=(
            EvaluationTaskType.NEEDLE_IN_A_HAYSTACK
        ),
        request_id="request-001",
        success=True,
        answer="BLUE-731",
        model="local-llm",
        backend="transformers",
        device="cpu",
        kv_policy="sliding_window",
        kv_policy_config={"window_size": 16},
        quality=build_quality_score(passed),
        system_metrics=build_system_metrics(),
    )


class EvaluationExpectationTests(unittest.TestCase):
    def test_accepts_reference_and_keyword_signals(
        self,
    ) -> None:
        expectation = build_expectation()

        self.assertEqual(
            expectation.reference_answer,
            "BLUE-731",
        )
        self.assertEqual(
            expectation.required_keywords,
            ["BLUE-731"],
        )

    def test_rejects_expectation_without_signal(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValidationError,
            "at least one scoring expectation is required",
        ):
            EvaluationExpectation()


class EvaluationSampleTests(unittest.TestCase):
    def test_serializes_versioned_sample(
        self,
    ) -> None:
        sample = build_sample()
        payload = sample.model_dump(mode="json")

        self.assertEqual(payload["schema_version"], "1.0")
        self.assertEqual(
            payload["task_type"],
            "needle_in_a_haystack",
        )
        self.assertEqual(
            payload["information_position"],
            "middle",
        )

    def test_rejects_unknown_fields(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValidationError,
            "extra_forbidden",
        ):
            EvaluationSample(
                sample_id="needle-001",
                task_type=(
                    EvaluationTaskType
                    .NEEDLE_IN_A_HAYSTACK
                ),
                prompt="test prompt",
                expectation=build_expectation(),
                unknown_field="not allowed",
            )


class EvaluationDatasetTests(unittest.TestCase):
    def test_accepts_unique_sample_ids(
        self,
    ) -> None:
        dataset = EvaluationDataset(
            dataset_name="needle-smoke",
            dataset_version="1.0",
            samples=[
                build_sample("needle-001"),
                build_sample("needle-002"),
            ],
        )

        self.assertEqual(len(dataset.samples), 2)

    def test_rejects_duplicate_sample_ids(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValidationError,
            "sample_id values must be unique",
        ):
            EvaluationDataset(
                dataset_name="needle-smoke",
                dataset_version="1.0",
                samples=[
                    build_sample("needle-001"),
                    build_sample("needle-001"),
                ],
            )


class SystemMetricsTests(unittest.TestCase):
    def test_rejects_negative_metric(
        self,
    ) -> None:
        payload = build_system_metrics().model_dump()
        payload["latency_ms"] = -1

        with self.assertRaises(ValidationError):
            SystemMetrics.model_validate(payload)


class QualityScoreTests(unittest.TestCase):
    def test_rejects_score_above_one(
        self,
    ) -> None:
        with self.assertRaises(ValidationError):
            QualityScore(
                overall_score=1.1,
                passed=True,
            )


class EvaluationResultTests(unittest.TestCase):
    def test_accepts_complete_success_result(
        self,
    ) -> None:
        result = build_success_result()

        self.assertTrue(result.success)
        self.assertIsNotNone(result.quality)
        self.assertIsNotNone(result.system_metrics)

    def test_success_requires_quality_scores(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValidationError,
            "successful result requires quality scores",
        ):
            EvaluationResult(
                run_id="run-001",
                sample_id="needle-001",
                task_type=(
                    EvaluationTaskType
                    .NEEDLE_IN_A_HAYSTACK
                ),
                success=True,
                answer="BLUE-731",
                model="local-llm",
                kv_policy="full",
                system_metrics=build_system_metrics(),
            )

    def test_success_requires_system_metrics(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValidationError,
            "successful result requires system metrics",
        ):
            EvaluationResult(
                run_id="run-001",
                sample_id="needle-001",
                task_type=(
                    EvaluationTaskType
                    .NEEDLE_IN_A_HAYSTACK
                ),
                success=True,
                answer="BLUE-731",
                model="local-llm",
                kv_policy="full",
                quality=build_quality_score(),
            )

    def test_failed_result_requires_error(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValidationError,
            "failed result requires an error message",
        ):
            EvaluationResult(
                run_id="run-001",
                sample_id="needle-001",
                task_type=(
                    EvaluationTaskType
                    .NEEDLE_IN_A_HAYSTACK
                ),
                success=False,
                model="local-llm",
                kv_policy="full",
            )

    def test_failed_result_accepts_error(
        self,
    ) -> None:
        result = EvaluationResult(
            run_id="run-001",
            sample_id="needle-001",
            task_type=(
                EvaluationTaskType
                .NEEDLE_IN_A_HAYSTACK
            ),
            success=False,
            model="local-llm",
            kv_policy="full",
            error="request timeout",
        )

        self.assertFalse(result.success)
        self.assertEqual(result.error, "request timeout")


class EvaluationRunOutputTests(unittest.TestCase):
    def test_accepts_matching_summary_counts(
        self,
    ) -> None:
        result = build_success_result()

        output = EvaluationRunOutput(
            run=EvaluationRunMetadata(
                run_id="run-001",
                dataset_name="needle-smoke",
                dataset_version="1.0",
                model="local-llm",
                kv_policy="sliding_window",
                kv_policy_config={"window_size": 16},
                started_at=datetime.now(timezone.utc),
            ),
            summary=EvaluationRunSummary(
                sample_count=1,
                success_count=1,
                error_count=0,
                passed_count=1,
                pass_rate=1.0,
                average_overall_score=1.0,
            ),
            results=[result],
        )

        payload = output.model_dump(mode="json")

        self.assertEqual(payload["schema_version"], "1.0")
        self.assertEqual(
            payload["summary"]["success_count"],
            1,
        )

    def test_rejects_incorrect_summary_counts(
        self,
    ) -> None:
        result = build_success_result()

        with self.assertRaisesRegex(
            ValidationError,
            "summary counts do not match results",
        ):
            EvaluationRunOutput(
                run=EvaluationRunMetadata(
                    run_id="run-001",
                    dataset_name="needle-smoke",
                    dataset_version="1.0",
                    model="local-llm",
                ),
                summary=EvaluationRunSummary(
                    sample_count=2,
                    success_count=2,
                    error_count=0,
                    passed_count=2,
                    pass_rate=1.0,
                    average_overall_score=1.0,
                ),
                results=[result],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)