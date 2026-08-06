from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


SCHEMA_VERSION = "1.0"


class StrictModel(BaseModel):
    """Base model for versioned evaluation data contracts."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )


class EvaluationTaskType(str, Enum):
    """Supported quality-evaluation task families."""

    NEEDLE_IN_A_HAYSTACK = "needle_in_a_haystack"
    LONG_CONTEXT_QA = "long_context_qa"
    MULTI_INSTRUCTION = "multi_instruction"
    INSTRUCTION_ORDER = "instruction_order"
    KEY_INFORMATION_POSITION = "key_information_position"
    SYSTEM_PROMPT_RETENTION = "system_prompt_retention"


class InformationPosition(str, Enum):
    """Location of protected or queried information in the context."""

    BEGINNING = "beginning"
    MIDDLE = "middle"
    END = "end"
    DISTRIBUTED = "distributed"
    NOT_APPLICABLE = "not_applicable"


class EvaluationExpectation(StrictModel):
    """Expected signals used by one or more quality scorers."""

    reference_answer: str | None = Field(
        default=None,
        description="Canonical answer used for exact-match scoring.",
    )
    required_keywords: list[str] = Field(
        default_factory=list,
        description="Keywords expected to appear in the generated answer.",
    )
    required_instructions: list[str] = Field(
        default_factory=list,
        description="Human-readable instructions that must be satisfied.",
    )
    forbidden_keywords: list[str] = Field(
        default_factory=list,
        description="Keywords that must not appear in the generated answer.",
    )
    expected_format: str | None = Field(
        default=None,
        description="Expected output format such as JSON, list, or table.",
    )
    case_sensitive: bool = Field(
        default=False,
        description="Whether textual scoring is case-sensitive.",
    )

    @model_validator(mode="after")
    def require_scoring_signal(self) -> "EvaluationExpectation":
        has_reference = bool(
            self.reference_answer
            and self.reference_answer.strip()
        )
        has_signal = any(
            [
                has_reference,
                self.required_keywords,
                self.required_instructions,
                self.forbidden_keywords,
                self.expected_format,
            ]
        )

        if not has_signal:
            raise ValueError(
                "at least one scoring expectation is required"
            )

        return self


class EvaluationSample(StrictModel):
    """One versioned quality-evaluation sample."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    sample_id: str = Field(min_length=1)
    task_type: EvaluationTaskType

    prompt: str = Field(min_length=1)
    system_prompt: str | None = None

    expectation: EvaluationExpectation

    information_position: InformationPosition = (
        InformationPosition.NOT_APPLICABLE
    )
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluationDataset(StrictModel):
    """A named and versioned collection of evaluation samples."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    dataset_name: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    description: str = ""
    samples: list[EvaluationSample] = Field(min_length=1)

    @model_validator(mode="after")
    def require_unique_sample_ids(self) -> "EvaluationDataset":
        sample_ids = [
            sample.sample_id
            for sample in self.samples
        ]

        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError(
                "sample_id values must be unique"
            )

        return self


class EvaluationRunMetadata(StrictModel):
    """Configuration shared by all samples in one experiment run."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION

    run_id: str = Field(min_length=1)
    dataset_name: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)

    model: str = Field(min_length=1)
    max_tokens: int = Field(default=64, ge=1)

    kv_policy: str = Field(default="noop", min_length=1)
    kv_policy_config: dict[str, Any] = Field(
        default_factory=dict
    )

    repeat: int = Field(default=1, ge=1)
    seed: int | None = None
    started_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    notes: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SystemMetrics(StrictModel):
    """System metrics aligned with the existing ChatResponse fields."""

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)

    latency_ms: float = Field(ge=0)
    prefill_ms: float = Field(ge=0)
    decode_ms: float = Field(ge=0)
    ttft_ms: float = Field(ge=0)
    avg_itl_ms: float = Field(ge=0)
    tokens_per_second: float = Field(ge=0)

    kv_cache_tokens: int = Field(ge=0)
    kv_cache_memory_bytes: int = Field(ge=0)
    kv_cache_memory_mb: float = Field(ge=0)

    kv_policy_applied_count: int = Field(default=0, ge=0)
    kv_policy_tokens_before: int = Field(default=0, ge=0)
    kv_policy_tokens_after: int = Field(default=0, ge=0)
    kv_policy_evicted_tokens: int = Field(default=0, ge=0)

    client_elapsed_ms: float | None = Field(
        default=None,
        ge=0,
    )


class QualityScore(StrictModel):
    """Quality scores and explainable scoring evidence."""

    exact_match: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )
    keyword_recall: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )
    instruction_following_rate: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )
    format_correct: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    overall_score: float = Field(ge=0, le=1)
    passed: bool

    matched_keywords: list[str] = Field(
        default_factory=list
    )
    missing_keywords: list[str] = Field(
        default_factory=list
    )

    satisfied_instructions: list[str] = Field(
        default_factory=list
    )
    failed_instructions: list[str] = Field(
        default_factory=list
    )

    forbidden_keywords_found: list[str] = Field(
        default_factory=list
    )
    failure_reasons: list[str] = Field(
        default_factory=list
    )


class EvaluationResult(StrictModel):
    """Complete result for one sample in one experiment run."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION

    run_id: str = Field(min_length=1)
    sample_id: str = Field(min_length=1)
    task_type: EvaluationTaskType

    request_id: str | None = None
    success: bool

    answer: str = ""

    model: str = Field(min_length=1)
    backend: str = ""
    device: str = ""

    kv_policy: str = Field(min_length=1)
    kv_policy_config: dict[str, Any] = Field(
        default_factory=dict
    )

    quality: QualityScore | None = None
    system_metrics: SystemMetrics | None = None

    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_success_contract(self) -> "EvaluationResult":
        if self.success:
            if self.error:
                raise ValueError(
                    "successful result cannot contain an error"
                )

            if self.quality is None:
                raise ValueError(
                    "successful result requires quality scores"
                )

            if self.system_metrics is None:
                raise ValueError(
                    "successful result requires system metrics"
                )

        elif not self.error:
            raise ValueError(
                "failed result requires an error message"
            )

        return self


class EvaluationRunSummary(StrictModel):
    """Aggregate counts and quality values for one run."""

    sample_count: int = Field(ge=0)
    success_count: int = Field(ge=0)
    error_count: int = Field(ge=0)
    passed_count: int = Field(ge=0)

    pass_rate: float = Field(ge=0, le=1)
    average_overall_score: float = Field(ge=0, le=1)


class EvaluationRunOutput(StrictModel):
    """Versioned JSON document written for one evaluation run."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION

    run: EvaluationRunMetadata
    summary: EvaluationRunSummary
    results: list[EvaluationResult]

    @model_validator(mode="after")
    def validate_summary_counts(self) -> "EvaluationRunOutput":
        sample_count = len(self.results)
        success_count = sum(
            result.success
            for result in self.results
        )
        error_count = sample_count - success_count
        passed_count = sum(
            bool(
                result.quality
                and result.quality.passed
            )
            for result in self.results
        )

        expected_counts = (
            sample_count,
            success_count,
            error_count,
            passed_count,
        )
        actual_counts = (
            self.summary.sample_count,
            self.summary.success_count,
            self.summary.error_count,
            self.summary.passed_count,
        )

        if actual_counts != expected_counts:
            raise ValueError(
                "summary counts do not match results"
            )

        return self