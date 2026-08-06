import json
import re
from collections.abc import Mapping
from typing import Any

from evaluation.models import (
    EvaluationExpectation,
    QualityScore,
)


SUPPORTED_FORMATS = {
    "json",
    "list",
    "table",
    "plain_text",
    "non_empty",
}


def normalize_text(
    value: str,
    *,
    case_sensitive: bool,
) -> str:
    """Normalize whitespace and optionally normalize letter case."""

    normalized = " ".join(value.strip().split())

    if not case_sensitive:
        normalized = normalized.casefold()

    return normalized


def contains_text(
    answer: str,
    expected: str,
    *,
    case_sensitive: bool,
) -> bool:
    """Return whether expected text occurs in the answer."""

    normalized_answer = normalize_text(
        answer,
        case_sensitive=case_sensitive,
    )
    normalized_expected = normalize_text(
        expected,
        case_sensitive=case_sensitive,
    )

    return normalized_expected in normalized_answer


def score_exact_match(
    expectation: EvaluationExpectation,
    answer: str,
) -> float | None:
    """Score normalized exact match when a reference exists."""

    reference = expectation.reference_answer

    if reference is None:
        return None

    normalized_answer = normalize_text(
        answer,
        case_sensitive=expectation.case_sensitive,
    )
    normalized_reference = normalize_text(
        reference,
        case_sensitive=expectation.case_sensitive,
    )

    return float(normalized_answer == normalized_reference)


def score_required_keywords(
    expectation: EvaluationExpectation,
    answer: str,
) -> tuple[float | None, list[str], list[str]]:
    """Score required-keyword recall and return matching evidence."""

    required = expectation.required_keywords

    if not required:
        return None, [], []

    matched: list[str] = []
    missing: list[str] = []

    for keyword in required:
        if contains_text(
            answer,
            keyword,
            case_sensitive=expectation.case_sensitive,
        ):
            matched.append(keyword)
        else:
            missing.append(keyword)

    recall = len(matched) / len(required)

    return recall, matched, missing


def find_forbidden_keywords(
    expectation: EvaluationExpectation,
    answer: str,
) -> list[str]:
    """Return forbidden keywords found in the answer."""

    return [
        keyword
        for keyword in expectation.forbidden_keywords
        if contains_text(
            answer,
            keyword,
            case_sensitive=expectation.case_sensitive,
        )
    ]


def score_required_instructions(
    expectation: EvaluationExpectation,
    instruction_results: Mapping[str, bool] | None,
) -> tuple[float | None, list[str], list[str]]:
    """
    Score instructions using externally supplied deterministic judgments.

    The first version does not attempt to infer instruction satisfaction
    from free-form text. Every required instruction must therefore have an
    explicit Boolean result.
    """

    required = expectation.required_instructions

    if not required:
        return None, [], []

    if instruction_results is None:
        raise ValueError(
            "instruction_results are required when "
            "required_instructions are configured"
        )

    missing_judgments = [
        instruction
        for instruction in required
        if instruction not in instruction_results
    ]

    if missing_judgments:
        raise ValueError(
            "missing instruction judgments: "
            + ", ".join(missing_judgments)
        )

    satisfied = [
        instruction
        for instruction in required
        if bool(instruction_results[instruction])
    ]
    failed = [
        instruction
        for instruction in required
        if not bool(instruction_results[instruction])
    ]

    rate = len(satisfied) / len(required)

    return rate, satisfied, failed


def is_json_output(answer: str) -> bool:
    try:
        json.loads(answer)
    except (json.JSONDecodeError, TypeError):
        return False

    return True


def is_list_output(answer: str) -> bool:
    lines = [
        line.strip()
        for line in answer.splitlines()
        if line.strip()
    ]

    if not lines:
        return False

    list_pattern = re.compile(
        r"^(?:[-*+]|\d+[.)])\s+\S+"
    )

    return all(
        bool(list_pattern.match(line))
        for line in lines
    )


def is_markdown_table(answer: str) -> bool:
    lines = [
        line.strip()
        for line in answer.splitlines()
        if line.strip()
    ]

    if len(lines) < 2:
        return False

    if "|" not in lines[0]:
        return False

    separator_pattern = re.compile(
        r"^\|?\s*:?-{3,}:?\s*"
        r"(?:\|\s*:?-{3,}:?\s*)+\|?$"
    )

    return bool(separator_pattern.match(lines[1]))


def score_expected_format(
    expected_format: str | None,
    answer: str,
) -> float | None:
    """Score a small set of deterministic output formats."""

    if expected_format is None:
        return None

    format_name = expected_format.strip().lower()

    if format_name not in SUPPORTED_FORMATS:
        raise ValueError(
            "unsupported expected format: "
            f"{expected_format}"
        )

    if format_name == "json":
        valid = is_json_output(answer)
    elif format_name == "list":
        valid = is_list_output(answer)
    elif format_name == "table":
        valid = is_markdown_table(answer)
    else:
        valid = bool(answer.strip())

    return float(valid)


def average_scores(
    scores: list[float | None],
) -> float:
    defined_scores = [
        score
        for score in scores
        if score is not None
    ]

    if not defined_scores:
        return 1.0

    return sum(defined_scores) / len(defined_scores)


def score_text_response(
    expectation: EvaluationExpectation,
    answer: str,
    *,
    instruction_results: Mapping[str, bool] | None = None,
    pass_threshold: float = 1.0,
) -> QualityScore:
    """Produce deterministic quality scores and failure evidence."""

    if not 0 <= pass_threshold <= 1:
        raise ValueError(
            "pass_threshold must be between 0 and 1"
        )

    exact_match = score_exact_match(
        expectation,
        answer,
    )

    (
        keyword_recall,
        matched_keywords,
        missing_keywords,
    ) = score_required_keywords(
        expectation,
        answer,
    )

    (
        instruction_following_rate,
        satisfied_instructions,
        failed_instructions,
    ) = score_required_instructions(
        expectation,
        instruction_results,
    )

    format_correct = score_expected_format(
        expectation.expected_format,
        answer,
    )

    forbidden_keywords_found = (
        find_forbidden_keywords(
            expectation,
            answer,
        )
    )

    forbidden_compliance: float | None = None

    if expectation.forbidden_keywords:
        forbidden_compliance = float(
            not forbidden_keywords_found
        )

    overall_score = average_scores(
        [
            exact_match,
            keyword_recall,
            instruction_following_rate,
            format_correct,
            forbidden_compliance,
        ]
    )

    failure_reasons: list[str] = []

    if exact_match == 0:
        failure_reasons.append(
            "answer does not exactly match reference"
        )

    if missing_keywords:
        failure_reasons.append(
            "missing required keywords: "
            + ", ".join(missing_keywords)
        )

    if failed_instructions:
        failure_reasons.append(
            "failed required instructions: "
            + ", ".join(failed_instructions)
        )

    if forbidden_keywords_found:
        failure_reasons.append(
            "forbidden keywords found: "
            + ", ".join(forbidden_keywords_found)
        )

    if format_correct == 0:
        failure_reasons.append(
            "answer does not match expected format: "
            + str(expectation.expected_format)
        )

    passed = (
        overall_score >= pass_threshold
        and not forbidden_keywords_found
    )

    return QualityScore(
        exact_match=exact_match,
        keyword_recall=keyword_recall,
        instruction_following_rate=(
            instruction_following_rate
        ),
        format_correct=format_correct,
        overall_score=round(overall_score, 6),
        passed=passed,
        matched_keywords=matched_keywords,
        missing_keywords=missing_keywords,
        satisfied_instructions=satisfied_instructions,
        failed_instructions=failed_instructions,
        forbidden_keywords_found=(
            forbidden_keywords_found
        ),
        failure_reasons=failure_reasons,
    )