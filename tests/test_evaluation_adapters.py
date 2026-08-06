import unittest

from pydantic import BaseModel, ValidationError

from app.inference.result import GenerationResult
from evaluation.adapters import (
    response_to_mapping,
    system_metrics_from_response,
)


def build_metric_payload() -> dict[str, object]:
    return {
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
        "kv_policy_applied_count": 8,
        "kv_policy_tokens_before": 17,
        "kv_policy_tokens_after": 16,
        "kv_policy_evicted_tokens": 24,
        "client_elapsed_ms": 22.0,
    }


def build_generation_result() -> GenerationResult:
    return GenerationResult(
        request_id="request-001",
        answer="BLUE-731",
        model="local-llm",
        backend="transformers",
        device="cpu",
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
        kv_policy="sliding_window",
        kv_policy_applied_count=8,
        kv_policy_tokens_before=17,
        kv_policy_tokens_after=16,
        kv_policy_evicted_tokens=24,
    )


class FakePydanticResponse(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    latency_ms: float
    prefill_ms: float
    decode_ms: float
    ttft_ms: float
    avg_itl_ms: float
    tokens_per_second: float

    kv_cache_tokens: int
    kv_cache_memory_bytes: int
    kv_cache_memory_mb: float

    kv_policy_applied_count: int = 0
    kv_policy_tokens_before: int = 0
    kv_policy_tokens_after: int = 0
    kv_policy_evicted_tokens: int = 0
    client_elapsed_ms: float | None = None


class ResponseToMappingTests(unittest.TestCase):
    def test_converts_mapping(
        self,
    ) -> None:
        payload = build_metric_payload()

        converted = response_to_mapping(payload)

        self.assertEqual(converted, payload)
        self.assertIsNot(converted, payload)

    def test_converts_dataclass_instance(
        self,
    ) -> None:
        converted = response_to_mapping(
            build_generation_result()
        )

        self.assertEqual(
            converted["request_id"],
            "request-001",
        )
        self.assertEqual(
            converted["kv_cache_tokens"],
            16,
        )

    def test_converts_pydantic_model(
        self,
    ) -> None:
        response = FakePydanticResponse(
            **build_metric_payload()
        )

        converted = response_to_mapping(response)

        self.assertEqual(
            converted["total_tokens"],
            40,
        )
        self.assertEqual(
            converted["client_elapsed_ms"],
            22.0,
        )

    def test_rejects_unsupported_object(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            TypeError,
            "response must be a Pydantic model",
        ):
            response_to_mapping(object())


class SystemMetricsAdapterTests(unittest.TestCase):
    def test_converts_generation_result(
        self,
    ) -> None:
        metrics = system_metrics_from_response(
            build_generation_result()
        )

        self.assertEqual(metrics.prompt_tokens, 32)
        self.assertEqual(metrics.completion_tokens, 8)
        self.assertEqual(metrics.total_tokens, 40)
        self.assertEqual(metrics.kv_cache_tokens, 16)
        self.assertEqual(
            metrics.kv_policy_evicted_tokens,
            24,
        )

    def test_converts_mapping_with_client_elapsed(
        self,
    ) -> None:
        metrics = system_metrics_from_response(
            build_metric_payload()
        )

        self.assertEqual(
            metrics.client_elapsed_ms,
            22.0,
        )

    def test_optional_metrics_use_defaults(
        self,
    ) -> None:
        payload = build_metric_payload()

        payload.pop("kv_policy_applied_count")
        payload.pop("kv_policy_tokens_before")
        payload.pop("kv_policy_tokens_after")
        payload.pop("kv_policy_evicted_tokens")
        payload.pop("client_elapsed_ms")

        metrics = system_metrics_from_response(
            payload
        )

        self.assertEqual(
            metrics.kv_policy_applied_count,
            0,
        )
        self.assertEqual(
            metrics.kv_policy_tokens_before,
            0,
        )
        self.assertEqual(
            metrics.kv_policy_tokens_after,
            0,
        )
        self.assertEqual(
            metrics.kv_policy_evicted_tokens,
            0,
        )
        self.assertIsNone(
            metrics.client_elapsed_ms
        )

    def test_rejects_missing_required_fields(
        self,
    ) -> None:
        payload = build_metric_payload()
        payload.pop("ttft_ms")

        with self.assertRaisesRegex(
            ValueError,
            "response is missing required system metric fields: ttft_ms",
        ):
            system_metrics_from_response(payload)

    def test_rejects_inconsistent_total_tokens(
        self,
    ) -> None:
        payload = build_metric_payload()
        payload["total_tokens"] = 41

        with self.assertRaisesRegex(
            ValueError,
            "total_tokens must equal",
        ):
            system_metrics_from_response(payload)

    def test_rejects_negative_metric(
        self,
    ) -> None:
        payload = build_metric_payload()
        payload["latency_ms"] = -1.0

        with self.assertRaises(ValidationError):
            system_metrics_from_response(payload)


if __name__ == "__main__":
    unittest.main(verbosity=2)