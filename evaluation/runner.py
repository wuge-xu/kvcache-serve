import json
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import requests

from evaluation.adapters import (
    response_to_mapping,
    system_metrics_from_response,
)
from evaluation.models import (
    EvaluationDataset,
    EvaluationResult,
    EvaluationRunMetadata,
    EvaluationRunOutput,
    EvaluationRunSummary,
    EvaluationSample,
)
from evaluation.scoring import score_text_response


RequestSender = Callable[
    [EvaluationSample, EvaluationRunMetadata],
    Any,
]

InstructionJudge = Callable[
    [EvaluationSample, str],
    Mapping[str, bool] | None,
]


def create_run_id(
    prefix: str = "evaluation",
) -> str:
    """Create a compact identifier for one evaluation run."""

    normalized_prefix = (
        prefix.strip()
        .lower()
        .replace(" ", "-")
        or "evaluation"
    )

    return (
        f"{normalized_prefix}-"
        f"{uuid.uuid4().hex[:12]}"
    )


def load_dataset(
    path: str | Path,
) -> EvaluationDataset:
    """Load and validate a versioned evaluation dataset."""

    dataset_path = Path(path)

    try:
        raw_data = json.loads(
            dataset_path.read_text(
                encoding="utf-8"
            )
        )
    except FileNotFoundError as error:
        raise ValueError(
            f"evaluation dataset not found: {dataset_path}"
        ) from error
    except json.JSONDecodeError as error:
        raise ValueError(
            f"evaluation dataset is not valid JSON: "
            f"{dataset_path}"
        ) from error

    if not isinstance(raw_data, dict):
        raise ValueError(
            "evaluation dataset root must be a JSON object"
        )

    return EvaluationDataset.model_validate(
        raw_data
    )


def save_run_output(
    path: str | Path,
    output: EvaluationRunOutput,
) -> Path:
    """Write one validated evaluation run as UTF-8 JSON."""

    output_path = Path(path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            output.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return output_path


def build_chat_payload(
    sample: EvaluationSample,
    run: EvaluationRunMetadata,
) -> dict[str, Any]:
    """Build the existing /chat request payload."""

    return {
        "prompt": sample.prompt,
        "system_prompt": sample.system_prompt,
        "model": run.model,
        "max_tokens": run.max_tokens,
        "kv_policy": run.kv_policy,
        "kv_policy_config": dict(
            run.kv_policy_config
        ),
    }


def send_chat_request(
    base_url: str,
    sample: EvaluationSample,
    run: EvaluationRunMetadata,
    *,
    timeout_seconds: float = 120.0,
) -> dict[str, Any]:
    """Send one sample to the existing synchronous /chat API."""

    url = f"{base_url.rstrip('/')}/chat"
    payload = build_chat_payload(
        sample,
        run,
    )

    try:
        response = requests.post(
            url,
            json=payload,
            timeout=timeout_seconds,
        )
    except requests.RequestException as error:
        raise RuntimeError(
            f"chat request failed: {error}"
        ) from error

    if response.status_code != 200:
        body = response.text.strip()

        raise RuntimeError(
            "chat request failed with status "
            f"{response.status_code}: {body}"
        )

    try:
        response_data = response.json()
    except requests.JSONDecodeError as error:
        raise RuntimeError(
            "chat response is not valid JSON"
        ) from error

    if not isinstance(
        response_data,
        Mapping,
    ):
        raise RuntimeError(
            "chat response root must be a JSON object"
        )

    return dict(response_data)


def make_http_sender(
    base_url: str,
    *,
    timeout_seconds: float = 120.0,
) -> RequestSender:
    """Create a RequestSender backed by the existing /chat API."""

    def sender(
        sample: EvaluationSample,
        run: EvaluationRunMetadata,
    ) -> dict[str, Any]:
        return send_chat_request(
            base_url,
            sample,
            run,
            timeout_seconds=timeout_seconds,
        )

    return sender


def build_run_summary(
    results: list[EvaluationResult],
) -> EvaluationRunSummary:
    """Aggregate execution and quality counts for one run."""

    sample_count = len(results)
    success_count = sum(
        result.success
        for result in results
    )
    error_count = (
        sample_count - success_count
    )
    passed_count = sum(
        bool(
            result.quality
            and result.quality.passed
        )
        for result in results
    )

    quality_scores = [
        result.quality.overall_score
        for result in results
        if result.quality is not None
    ]

    pass_rate = (
        passed_count / sample_count
        if sample_count
        else 0.0
    )

    average_overall_score = (
        sum(quality_scores)
        / len(quality_scores)
        if quality_scores
        else 0.0
    )

    return EvaluationRunSummary(
        sample_count=sample_count,
        success_count=success_count,
        error_count=error_count,
        passed_count=passed_count,
        pass_rate=round(
            pass_rate,
            6,
        ),
        average_overall_score=round(
            average_overall_score,
            6,
        ),
    )


def build_success_result(
    *,
    run: EvaluationRunMetadata,
    sample: EvaluationSample,
    response: Any,
    client_elapsed_ms: float,
    repeat_index: int,
    instruction_results: (
        Mapping[str, bool] | None
    ) = None,
    pass_threshold: float = 1.0,
) -> EvaluationResult:
    """Convert one successful inference response into a result."""

    payload = response_to_mapping(
        response
    )

    if payload.get("success") is False:
        raise RuntimeError(
            str(
                payload.get("error")
                or "inference request failed"
            )
        )

    payload.setdefault(
        "client_elapsed_ms",
        client_elapsed_ms,
    )

    answer = payload.get(
        "answer",
        "",
    )

    if not isinstance(answer, str):
        raise ValueError(
            "response answer must be a string"
        )

    system_metrics = (
        system_metrics_from_response(
            payload
        )
    )

    quality = score_text_response(
        sample.expectation,
        answer,
        instruction_results=instruction_results,
        pass_threshold=pass_threshold,
    )

    request_id_value = payload.get(
        "request_id"
    )

    request_id = (
        str(request_id_value)
        if request_id_value is not None
        else None
    )

    return EvaluationResult(
        run_id=run.run_id,
        sample_id=sample.sample_id,
        task_type=sample.task_type,
        request_id=request_id,
        success=True,
        answer=answer,
        model=str(
            payload.get("model")
            or run.model
        ),
        backend=str(
            payload.get("backend")
            or ""
        ),
        device=str(
            payload.get("device")
            or ""
        ),
        kv_policy=str(
            payload.get("kv_policy")
            or run.kv_policy
        ),
        kv_policy_config=dict(
            run.kv_policy_config
        ),
        quality=quality,
        system_metrics=system_metrics,
        metadata={
            "repeat_index": repeat_index,
            "information_position": (
                sample.information_position.value
            ),
            "sample_tags": list(
                sample.tags
            ),
            "sample_metadata": dict(
                sample.metadata
            ),
        },
    )


def build_failure_result(
    *,
    run: EvaluationRunMetadata,
    sample: EvaluationSample,
    error: str,
    client_elapsed_ms: float,
    repeat_index: int,
) -> EvaluationResult:
    """Create a structured failed result."""

    return EvaluationResult(
        run_id=run.run_id,
        sample_id=sample.sample_id,
        task_type=sample.task_type,
        success=False,
        model=run.model,
        kv_policy=run.kv_policy,
        kv_policy_config=dict(
            run.kv_policy_config
        ),
        error=error,
        metadata={
            "repeat_index": repeat_index,
            "client_elapsed_ms": (
                client_elapsed_ms
            ),
            "information_position": (
                sample.information_position.value
            ),
            "sample_tags": list(
                sample.tags
            ),
            "sample_metadata": dict(
                sample.metadata
            ),
        },
    )


def validate_run_matches_dataset(
    dataset: EvaluationDataset,
    run: EvaluationRunMetadata,
) -> None:
    """Prevent accidental execution against mismatched metadata."""

    if (
        run.dataset_name
        != dataset.dataset_name
    ):
        raise ValueError(
            "run dataset_name does not match dataset"
        )

    if (
        run.dataset_version
        != dataset.dataset_version
    ):
        raise ValueError(
            "run dataset_version does not match dataset"
        )


def run_evaluation(
    dataset: EvaluationDataset,
    run: EvaluationRunMetadata,
    request_sender: RequestSender,
    *,
    instruction_judge: (
        InstructionJudge | None
    ) = None,
    pass_threshold: float = 1.0,
) -> EvaluationRunOutput:
    """Execute, score, and aggregate one evaluation run."""

    validate_run_matches_dataset(
        dataset,
        run,
    )

    if not 0 <= pass_threshold <= 1:
        raise ValueError(
            "pass_threshold must be between 0 and 1"
        )

    results: list[EvaluationResult] = []

    for repeat_index in range(
        1,
        run.repeat + 1,
    ):
        for sample in dataset.samples:
            started = time.perf_counter()

            try:
                response = request_sender(
                    sample,
                    run,
                )

                elapsed_ms = round(
                    (
                        time.perf_counter()
                        - started
                    )
                    * 1000,
                    3,
                )

                response_payload = (
                    response_to_mapping(
                        response
                    )
                )

                answer = response_payload.get(
                    "answer",
                    "",
                )

                if not isinstance(
                    answer,
                    str,
                ):
                    raise ValueError(
                        "response answer must be a string"
                    )

                instruction_results = None

                if instruction_judge is not None:
                    instruction_results = (
                        instruction_judge(
                            sample,
                            answer,
                        )
                    )

                result = build_success_result(
                    run=run,
                    sample=sample,
                    response=response_payload,
                    client_elapsed_ms=elapsed_ms,
                    repeat_index=repeat_index,
                    instruction_results=(
                        instruction_results
                    ),
                    pass_threshold=pass_threshold,
                )

            except Exception as error:
                elapsed_ms = round(
                    (
                        time.perf_counter()
                        - started
                    )
                    * 1000,
                    3,
                )

                result = build_failure_result(
                    run=run,
                    sample=sample,
                    error=(
                        f"{type(error).__name__}: "
                        f"{error}"
                    ),
                    client_elapsed_ms=(
                        elapsed_ms
                    ),
                    repeat_index=repeat_index,
                )

            results.append(result)

    summary = build_run_summary(
        results
    )

    return EvaluationRunOutput(
        run=run,
        summary=summary,
        results=results,
    )