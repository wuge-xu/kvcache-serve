from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from typing import Any

from pydantic import BaseModel

from evaluation.models import SystemMetrics


REQUIRED_SYSTEM_METRIC_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "latency_ms",
    "prefill_ms",
    "decode_ms",
    "ttft_ms",
    "avg_itl_ms",
    "tokens_per_second",
    "kv_cache_tokens",
    "kv_cache_memory_bytes",
    "kv_cache_memory_mb",
)

OPTIONAL_SYSTEM_METRIC_FIELDS = (
    "kv_policy_applied_count",
    "kv_policy_tokens_before",
    "kv_policy_tokens_after",
    "kv_policy_evicted_tokens",
    "client_elapsed_ms",
)


def response_to_mapping(
    response: Any,
) -> dict[str, Any]:
    """
    Convert supported inference response objects into a plain mapping.

    Supported inputs:

    - Pydantic response models such as ChatResponse;
    - dictionaries returned by requests.Response.json();
    - dataclass objects such as GenerationResult.
    """

    if isinstance(response, BaseModel):
        return response.model_dump()

    if isinstance(response, Mapping):
        return dict(response)

    if (
        is_dataclass(response)
        and not isinstance(response, type)
    ):
        return asdict(response)

    raise TypeError(
        "response must be a Pydantic model, "
        "mapping, or dataclass instance"
    )


def system_metrics_from_response(
    response: Any,
) -> SystemMetrics:
    """
    Extract and validate system metrics from an inference response.

    Field names intentionally match the existing ChatResponse,
    GenerationResult, and benchmark JSON contracts.
    """

    payload = response_to_mapping(response)

    missing_fields = [
        field
        for field in REQUIRED_SYSTEM_METRIC_FIELDS
        if field not in payload
    ]

    if missing_fields:
        raise ValueError(
            "response is missing required system metric fields: "
            + ", ".join(missing_fields)
        )

    metric_payload = {
        field: payload[field]
        for field in REQUIRED_SYSTEM_METRIC_FIELDS
    }

    for field in OPTIONAL_SYSTEM_METRIC_FIELDS:
        if field in payload:
            metric_payload[field] = payload[field]

    metrics = SystemMetrics.model_validate(
        metric_payload
    )

    expected_total_tokens = (
        metrics.prompt_tokens
        + metrics.completion_tokens
    )

    if metrics.total_tokens != expected_total_tokens:
        raise ValueError(
            "total_tokens must equal "
            "prompt_tokens + completion_tokens"
        )

    return metrics