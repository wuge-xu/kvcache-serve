from __future__ import annotations

import argparse
import csv
import json
import statistics
import threading
import time
from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed,
)
from datetime import datetime
from pathlib import Path
from typing import Any

from vllm_metrics_sampler import (
    VLLMMetricsSample,
    VLLMMetricsSampler,
)
from vllm_streaming_client import (
    send_stream_request,
)


DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_MODEL = "Qwen3-1.7B"

DEFAULT_MAX_TOKENS = 256
DEFAULT_MIN_TOKENS = 256

DEFAULT_REQUEST_TIMEOUT = 120.0

DEFAULT_METRICS_INTERVAL = 0.05
DEFAULT_METRICS_TIMEOUT = 2.0

DEFAULT_PRE_SAMPLE_SECONDS = 0.5
DEFAULT_POST_SAMPLE_SECONDS = 0.5

DEFAULT_BOUNDARY_THRESHOLD = 0.97


def percentile(
    values: list[float],
    p: float,
) -> float | None:
    if not values:
        return None

    ordered = sorted(values)

    index = int(
        round(
            (p / 100.0)
            * (len(ordered) - 1)
        )
    )

    return ordered[index]


def collect_float(
    results: list[dict[str, Any]],
    field: str,
) -> list[float]:
    values: list[float] = []

    for result in results:
        if not result.get("success"):
            continue

        value = result.get(field)

        if value is None:
            continue

        try:
            values.append(
                float(value)
            )
        except (TypeError, ValueError):
            continue

    return values


def mean_or_none(
    values: list[float],
) -> float | None:
    if not values:
        return None

    return round(
        statistics.mean(values),
        4,
    )


def percentile_or_none(
    values: list[float],
    p: float,
) -> float | None:
    value = percentile(
        values,
        p,
    )

    if value is None:
        return None

    return round(
        value,
        4,
    )


def load_workload(
    path: Path,
) -> tuple[
    list[str],
    dict[str, Any],
]:
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        payload = json.load(file)

    if not isinstance(payload, dict):
        raise ValueError(
            "workload root must be an object"
        )

    prompts = payload.get(
        "prompts"
    )

    if not isinstance(prompts, list):
        raise ValueError(
            "workload.prompts must be a list"
        )

    normalized = [
        str(prompt)
        for prompt in prompts
        if str(prompt).strip()
    ]

    if not normalized:
        raise ValueError(
            "workload contains no prompts"
        )

    metadata = payload.get(
        "metadata",
        {},
    )

    if not isinstance(
        metadata,
        dict,
    ):
        raise ValueError(
            "workload.metadata must be an object"
        )

    return (
        normalized,
        metadata,
    )


def validate_args(
    args: argparse.Namespace,
    prompts: list[str],
) -> None:
    if args.concurrency <= 0:
        raise ValueError(
            "--concurrency must be positive"
        )

    if args.max_tokens <= 0:
        raise ValueError(
            "--max-tokens must be positive"
        )

    if args.min_tokens < 0:
        raise ValueError(
            "--min-tokens must not be negative"
        )

    if (
        args.min_tokens
        > args.max_tokens
    ):
        raise ValueError(
            "--min-tokens must not exceed "
            "--max-tokens"
        )

    if args.request_timeout <= 0:
        raise ValueError(
            "--request-timeout must be positive"
        )

    if args.metrics_interval <= 0:
        raise ValueError(
            "--metrics-interval must be positive"
        )

    if args.metrics_timeout <= 0:
        raise ValueError(
            "--metrics-timeout must be positive"
        )

    if args.pre_sample_seconds < 0:
        raise ValueError(
            "--pre-sample-seconds must not be negative"
        )

    if args.post_sample_seconds < 0:
        raise ValueError(
            "--post-sample-seconds must not be negative"
        )

    if not (
        0.0
        <= args.boundary_threshold
        <= 1.0
    ):
        raise ValueError(
            "--boundary-threshold must be "
            "between 0 and 1"
        )

    if (
        args.kv_capacity_tokens
        is not None
        and args.kv_capacity_tokens <= 0
    ):
        raise ValueError(
            "--kv-capacity-tokens must be positive"
        )

    if args.kv_block_size <= 0:
        raise ValueError(
            "--kv-block-size must be positive"
        )

    if len(prompts) < args.concurrency:
        raise ValueError(
            "workload must contain at least "
            f"{args.concurrency} unique prompts; "
            f"found {len(prompts)}"
        )


def summarize_client_results(
    results: list[dict[str, Any]],
    *,
    elapsed_seconds: float,
    expected_prompt_tokens: (
        int | None
    ),
) -> dict[str, Any]:
    successes = [
        result
        for result in results
        if result.get("success")
    ]

    errors = [
        result
        for result in results
        if not result.get("success")
    ]

    ttft = collect_float(
        successes,
        "ttft_ms",
    )

    e2e = collect_float(
        successes,
        "e2e_ms",
    )

    tpot = collect_float(
        successes,
        "client_tpot_ms",
    )

    chunk_itl = collect_float(
        successes,
        "avg_chunk_itl_ms",
    )

    prompt_tokens = collect_float(
        successes,
        "prompt_tokens",
    )

    completion_tokens = (
        collect_float(
            successes,
            "completion_tokens",
        )
    )

    total_prompt_tokens = int(
        sum(prompt_tokens)
    )

    total_completion_tokens = int(
        sum(completion_tokens)
    )

    prompt_token_mismatches: list[
        dict[str, Any]
    ] = []

    if expected_prompt_tokens is not None:
        for result in successes:
            actual = result.get(
                "prompt_tokens"
            )

            if actual is None:
                prompt_token_mismatches.append(
                    {
                        "request_index": (
                            result.get(
                                "request_index"
                            )
                        ),
                        "expected": (
                            expected_prompt_tokens
                        ),
                        "actual": None,
                    }
                )

                continue

            if (
                int(actual)
                != expected_prompt_tokens
            ):
                prompt_token_mismatches.append(
                    {
                        "request_index": (
                            result.get(
                                "request_index"
                            )
                        ),
                        "expected": (
                            expected_prompt_tokens
                        ),
                        "actual": int(
                            actual
                        ),
                    }
                )

    return {
        "request_count": len(
            results
        ),
        "success_count": len(
            successes
        ),
        "error_count": len(
            errors
        ),
        "error_rate": (
            round(
                len(errors)
                / len(results),
                6,
            )
            if results
            else 0.0
        ),
        "benchmark_duration_seconds": (
            round(
                elapsed_seconds,
                4,
            )
        ),
        "request_throughput_rps": (
            round(
                len(successes)
                / elapsed_seconds,
                4,
            )
            if elapsed_seconds > 0
            else None
        ),
        "total_prompt_tokens": (
            total_prompt_tokens
        ),
        "total_completion_tokens": (
            total_completion_tokens
        ),
        "output_token_throughput_tps": (
            round(
                total_completion_tokens
                / elapsed_seconds,
                4,
            )
            if elapsed_seconds > 0
            else None
        ),
        "avg_ttft_ms": mean_or_none(
            ttft
        ),
        "p50_ttft_ms": (
            percentile_or_none(
                ttft,
                50,
            )
        ),
        "p95_ttft_ms": (
            percentile_or_none(
                ttft,
                95,
            )
        ),
        "p99_ttft_ms": (
            percentile_or_none(
                ttft,
                99,
            )
        ),
        "max_ttft_ms": (
            round(
                max(ttft),
                4,
            )
            if ttft
            else None
        ),
        "avg_e2e_ms": mean_or_none(
            e2e
        ),
        "p50_e2e_ms": (
            percentile_or_none(
                e2e,
                50,
            )
        ),
        "p95_e2e_ms": (
            percentile_or_none(
                e2e,
                95,
            )
        ),
        "p99_e2e_ms": (
            percentile_or_none(
                e2e,
                99,
            )
        ),
        "max_e2e_ms": (
            round(
                max(e2e),
                4,
            )
            if e2e
            else None
        ),
        "avg_client_tpot_ms": (
            mean_or_none(
                tpot
            )
        ),
        "p50_client_tpot_ms": (
            percentile_or_none(
                tpot,
                50,
            )
        ),
        "p95_client_tpot_ms": (
            percentile_or_none(
                tpot,
                95,
            )
        ),
        "avg_chunk_itl_ms": (
            mean_or_none(
                chunk_itl
            )
        ),
        "prompt_token_values": (
            sorted({
                int(value)
                for value in prompt_tokens
            })
        ),
        "completion_token_values": (
            sorted({
                int(value)
                for value
                in completion_tokens
            })
        ),
        "prompt_token_mismatches": (
            prompt_token_mismatches
        ),
        "notes": {
            "ttft": (
                "request start to first "
                "non-empty SSE content chunk"
            ),
            "client_tpot": (
                "(E2E - TTFT) / "
                "(completion_tokens - 1)"
            ),
            "chunk_itl": (
                "SSE content-chunk arrival "
                "interval; not guaranteed "
                "to equal server token-level ITL"
            ),
        },
    }


def build_theoretical_capacity_summary(
    *,
    concurrency: int,
    prompt_tokens: int | None,
    max_tokens: int,
    kv_capacity_tokens: int | None,
    kv_block_size: int,
) -> dict[str, Any]:
    if prompt_tokens is None:
        return {
            "available": False,
            "reason": (
                "workload metadata does not contain "
                "target_prompt_tokens"
            ),
        }

    max_sequence_tokens = (
        prompt_tokens
        + max_tokens
    )

    per_request_blocks = (
        max_sequence_tokens
        + kv_block_size
        - 1
    ) // kv_block_size

    total_required_blocks = (
        per_request_blocks
        * concurrency
    )

    summary: dict[str, Any] = {
        "available": True,
        "prompt_tokens_per_request": (
            prompt_tokens
        ),
        "max_completion_tokens_per_request": (
            max_tokens
        ),
        "max_sequence_tokens_per_request": (
            max_sequence_tokens
        ),
        "kv_block_size": (
            kv_block_size
        ),
        "blocks_per_request": (
            per_request_blocks
        ),
        "concurrency": concurrency,
        "total_required_blocks": (
            total_required_blocks
        ),
        "total_max_sequence_tokens": (
            max_sequence_tokens
            * concurrency
        ),
    }

    if kv_capacity_tokens is None:
        summary[
            "kv_capacity_tokens"
        ] = None

        summary[
            "theoretical_kv_usage_ratio"
        ] = None

        summary[
            "theoretical_kv_usage_percent"
        ] = None

        return summary

    capacity_blocks = (
        kv_capacity_tokens
        // kv_block_size
    )

    theoretical_ratio = (
        (
            max_sequence_tokens
            * concurrency
        )
        / kv_capacity_tokens
    )

    block_ratio = (
        total_required_blocks
        / capacity_blocks
    )

    summary.update(
        {
            "kv_capacity_tokens": (
                kv_capacity_tokens
            ),
            "capacity_blocks": (
                capacity_blocks
            ),
            "theoretical_kv_usage_ratio": (
                round(
                    theoretical_ratio,
                    8,
                )
            ),
            "theoretical_kv_usage_percent": (
                round(
                    theoretical_ratio
                    * 100.0,
                    4,
                )
            ),
            "theoretical_block_usage_ratio": (
                round(
                    block_ratio,
                    8,
                )
            ),
            "theoretical_block_usage_percent": (
                round(
                    block_ratio
                    * 100.0,
                    4,
                )
            ),
            "capacity_exceeded_by_tokens": (
                max(
                    0,
                    (
                        max_sequence_tokens
                        * concurrency
                    )
                    - kv_capacity_tokens,
                )
            ),
            "capacity_exceeded_by_blocks": (
                max(
                    0,
                    total_required_blocks
                    - capacity_blocks,
                )
            ),
        }
    )

    return summary


def build_boundary_samples(
    samples: list[VLLMMetricsSample],
    *,
    threshold: float,
) -> list[dict[str, Any]]:
    if not samples:
        return []

    preemption_baseline = (
        samples[0].num_preemptions_total
    )

    boundary_samples: list[
        dict[str, Any]
    ] = []

    for sample in samples:
        kv = (
            sample.kv_cache_usage_perc
            if sample.kv_cache_usage_perc
            is not None
            else 0.0
        )

        waiting = (
            sample.num_requests_waiting
            if sample.num_requests_waiting
            is not None
            else 0.0
        )

        preemption_increased = False

        if (
            preemption_baseline is not None
            and sample.num_preemptions_total
            is not None
            and (
                sample.num_preemptions_total
                > preemption_baseline
            )
        ):
            preemption_increased = True

        if (
            kv >= threshold
            or waiting > 0
            or preemption_increased
        ):
            boundary_samples.append(
                sample.to_dict()
            )

    return boundary_samples


def save_request_csv(
    path: Path,
    results: list[dict[str, Any]],
) -> None:
    fieldnames = [
        "request_index",
        "success",
        "status_code",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "finish_reason",
        "ttft_ms",
        "e2e_ms",
        "client_tpot_ms",
        "client_decode_tps",
        "avg_chunk_itl_ms",
        "content_chunk_count",
        "error",
    ]

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for result in results:
            writer.writerow(
                {
                    field: result.get(
                        field
                    )
                    for field
                    in fieldnames
                }
            )


def save_metrics_csv(
    path: Path,
    samples: list[VLLMMetricsSample],
) -> None:
    fieldnames = [
        "timestamp_unix",
        "elapsed_seconds",
        "kv_cache_usage_perc",
        "num_requests_running",
        "num_requests_waiting",
        "waiting_capacity",
        "waiting_deferred",
        "num_preemptions_total",
        "prefix_cache_queries_total",
        "prefix_cache_hits_total",
    ]

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for sample in samples:
            payload = (
                sample.to_dict()
            )

            writer.writerow(
                {
                    field: payload.get(
                        field
                    )
                    for field
                    in fieldnames
                }
            )


def run_pressure_batch(
    *,
    base_url: str,
    model: str,
    prompts: list[str],
    concurrency: int,
    max_tokens: int,
    min_tokens: int,
    ignore_eos: bool,
    request_timeout: float,
) -> tuple[
    list[dict[str, Any]],
    float,
]:
    selected_prompts = (
        prompts[:concurrency]
    )

    barrier = threading.Barrier(
        concurrency
    )

    def run_one(
        index: int,
        prompt: str,
    ) -> dict[str, Any]:
        barrier.wait()

        return send_stream_request(
            base_url=base_url,
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            ignore_eos=ignore_eos,
            request_timeout=(
                request_timeout
            ),
            request_index=index,
            temperature=0.0,
            enable_thinking=False,
        )

    started_at = (
        time.perf_counter()
    )

    results: list[
        dict[str, Any]
    ] = []

    with ThreadPoolExecutor(
        max_workers=concurrency
    ) as executor:
        futures = [
            executor.submit(
                run_one,
                index,
                prompt,
            )
            for index, prompt
            in enumerate(
                selected_prompts
            )
        ]

        for future in as_completed(
            futures
        ):
            results.append(
                future.result()
            )

    elapsed_seconds = (
        time.perf_counter()
        - started_at
    )

    results.sort(
        key=lambda item: (
            item.get(
                "request_index",
                0,
            )
        )
    )

    return (
        results,
        elapsed_seconds,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Long-context vLLM KV-cache pressure "
            "benchmark with dynamic scheduler metrics."
        )
    )

    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--workload",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
    )

    parser.add_argument(
        "--min-tokens",
        type=int,
        default=DEFAULT_MIN_TOKENS,
    )

    parser.add_argument(
        "--respect-eos",
        action="store_true",
        help=(
            "Allow EOS to stop generation. "
            "By default pressure runs ignore EOS."
        ),
    )

    parser.add_argument(
        "--request-timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT,
    )

    parser.add_argument(
        "--metrics-interval",
        type=float,
        default=DEFAULT_METRICS_INTERVAL,
    )

    parser.add_argument(
        "--metrics-timeout",
        type=float,
        default=DEFAULT_METRICS_TIMEOUT,
    )

    parser.add_argument(
        "--pre-sample-seconds",
        type=float,
        default=DEFAULT_PRE_SAMPLE_SECONDS,
    )

    parser.add_argument(
        "--post-sample-seconds",
        type=float,
        default=DEFAULT_POST_SAMPLE_SECONDS,
    )

    parser.add_argument(
        "--boundary-threshold",
        type=float,
        default=DEFAULT_BOUNDARY_THRESHOLD,
    )

    parser.add_argument(
        "--kv-capacity-tokens",
        type=int,
        default=None,
        help=(
            "Optional vLLM KV-cache token capacity "
            "used for theoretical boundary analysis."
        ),
    )

    parser.add_argument(
        "--kv-block-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "benchmark/results/kv_pressure"
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    prompts, workload_metadata = (
        load_workload(
            args.workload
        )
    )

    validate_args(
        args,
        prompts,
    )

    expected_prompt_tokens: (
        int | None
    ) = None

    raw_target = (
        workload_metadata.get(
            "target_prompt_tokens"
        )
    )

    if raw_target is not None:
        try:
            expected_prompt_tokens = (
                int(raw_target)
            )
        except (
            TypeError,
            ValueError,
        ):
            raise ValueError(
                "metadata.target_prompt_tokens "
                "must be an integer"
            )

    ignore_eos = (
        not args.respect_eos
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "===== KV PRESSURE BENCHMARK ====="
    )
    print(
        f"model={args.model}"
    )
    print(
        f"workload={args.workload}"
    )
    print(
        f"concurrency={args.concurrency}"
    )
    print(
        f"max_tokens={args.max_tokens}"
    )
    print(
        f"min_tokens={args.min_tokens}"
    )
    print(
        f"ignore_eos={ignore_eos}"
    )
    print(
        "metrics_interval_seconds="
        f"{args.metrics_interval}"
    )

    if (
        expected_prompt_tokens
        is not None
    ):
        print(
            "expected_prompt_tokens="
            f"{expected_prompt_tokens}"
        )

    if (
        args.kv_capacity_tokens
        is not None
    ):
        print(
            "kv_capacity_tokens="
            f"{args.kv_capacity_tokens}"
        )

    sampler = VLLMMetricsSampler(
        base_url=args.base_url,
        interval_seconds=(
            args.metrics_interval
        ),
        request_timeout=(
            args.metrics_timeout
        ),
    )

    sampler.start()

    try:
        if (
            args.pre_sample_seconds
            > 0
        ):
            time.sleep(
                args.pre_sample_seconds
            )

        results, elapsed_seconds = (
            run_pressure_batch(
                base_url=args.base_url,
                model=args.model,
                prompts=prompts,
                concurrency=(
                    args.concurrency
                ),
                max_tokens=(
                    args.max_tokens
                ),
                min_tokens=(
                    args.min_tokens
                ),
                ignore_eos=(
                    ignore_eos
                ),
                request_timeout=(
                    args.request_timeout
                ),
            )
        )

        if (
            args.post_sample_seconds
            > 0
        ):
            time.sleep(
                args.post_sample_seconds
            )

    finally:
        sampler.stop()

    metric_samples = (
        sampler.samples
    )

    metric_summary = (
        sampler.summary()
    )

    client_summary = (
        summarize_client_results(
            results,
            elapsed_seconds=(
                elapsed_seconds
            ),
            expected_prompt_tokens=(
                expected_prompt_tokens
            ),
        )
    )

    theoretical_summary = (
        build_theoretical_capacity_summary(
            concurrency=(
                args.concurrency
            ),
            prompt_tokens=(
                expected_prompt_tokens
            ),
            max_tokens=(
                args.max_tokens
            ),
            kv_capacity_tokens=(
                args.kv_capacity_tokens
            ),
            kv_block_size=(
                args.kv_block_size
            ),
        )
    )

    boundary_samples = (
        build_boundary_samples(
            metric_samples,
            threshold=(
                args.boundary_threshold
            ),
        )
    )

    timestamp = (
        datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
    )

    target_tag = (
        str(
            expected_prompt_tokens
        )
        if expected_prompt_tokens
        is not None
        else "unknown"
    )

    stem = (
        f"kv_pressure_"
        f"p{target_tag}_"
        f"c{args.concurrency}_"
        f"{timestamp}"
    )

    json_path = (
        args.output_dir
        / f"{stem}.json"
    )

    request_csv_path = (
        args.output_dir
        / f"{stem}_requests.csv"
    )

    metrics_csv_path = (
        args.output_dir
        / f"{stem}_metrics.csv"
    )

    payload = {
        "schema_version": "1.0",
        "configuration": {
            "base_url": (
                args.base_url
            ),
            "model": args.model,
            "workload": str(
                args.workload
            ),
            "concurrency": (
                args.concurrency
            ),
            "max_tokens": (
                args.max_tokens
            ),
            "min_tokens": (
                args.min_tokens
            ),
            "ignore_eos": (
                ignore_eos
            ),
            "thinking_enabled": (
                False
            ),
            "temperature": 0.0,
            "request_timeout_seconds": (
                args.request_timeout
            ),
            "metrics_interval_seconds": (
                args.metrics_interval
            ),
            "metrics_timeout_seconds": (
                args.metrics_timeout
            ),
            "pre_sample_seconds": (
                args.pre_sample_seconds
            ),
            "post_sample_seconds": (
                args.post_sample_seconds
            ),
            "boundary_threshold": (
                args.boundary_threshold
            ),
            "kv_capacity_tokens": (
                args.kv_capacity_tokens
            ),
            "kv_block_size": (
                args.kv_block_size
            ),
        },
        "workload_metadata": (
            workload_metadata
        ),
        "client_summary": (
            client_summary
        ),
        "metrics_summary": (
            metric_summary
        ),
        "theoretical_capacity": (
            theoretical_summary
        ),
        "boundary_samples": (
            boundary_samples
        ),
        "sampler_errors": (
            sampler.errors
        ),
        "results": results,
        "metric_samples": [
            sample.to_dict()
            for sample
            in metric_samples
        ],
    }

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=2,
        )

        file.write("\n")

    save_request_csv(
        request_csv_path,
        results,
    )

    save_metrics_csv(
        metrics_csv_path,
        metric_samples,
    )

    print()
    print(
        "===== CLIENT SUMMARY ====="
    )
    print(
        json.dumps(
            client_summary,
            ensure_ascii=False,
            indent=2,
        )
    )

    print()
    print(
        "===== METRICS SUMMARY ====="
    )
    print(
        json.dumps(
            metric_summary,
            ensure_ascii=False,
            indent=2,
        )
    )

    print()
    print(
        "===== THEORETICAL CAPACITY ====="
    )
    print(
        json.dumps(
            theoretical_summary,
            ensure_ascii=False,
            indent=2,
        )
    )

    print()
    print(
        "===== OUTPUT ====="
    )
    print(
        f"JSON={json_path}"
    )
    print(
        f"REQUEST_CSV={request_csv_path}"
    )
    print(
        f"METRICS_CSV={metrics_csv_path}"
    )


if __name__ == "__main__":
    main()
