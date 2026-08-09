import argparse
import csv
import json
import statistics
import time
from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed,
)
from datetime import datetime
from pathlib import Path
from typing import Any

import requests


def percentile(
    values: list[float],
    p: float,
) -> float:
    if not values:
        return 0.0

    ordered = sorted(values)

    index = int(
        round(
            (p / 100)
            * (len(ordered) - 1)
        )
    )

    return ordered[index]


def load_workload(
    path: str,
) -> dict[str, Any]:
    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def parse_json_object(
    raw_value: str,
) -> dict[str, Any]:
    try:
        value = json.loads(
            raw_value
        )

    except json.JSONDecodeError as error:
        raise ValueError(
            "kv-policy-config "
            "must be valid JSON"
        ) from error

    if not isinstance(
        value,
        dict,
    ):
        raise ValueError(
            "kv-policy-config "
            "must be a JSON object"
        )

    return value


def infer_metric_availability(
    data: dict[str, Any],
) -> dict[str, bool]:
    backend = str(
        data.get(
            "backend",
            "",
        )
    ).strip().lower()

    if backend == "vllm":
        return {
            "ttft": False,
            "itl": False,
            "prefill_decode": False,
            "kv_cache": False,
            "policy_runtime": False,
        }

    return {
        "ttft": (
            data.get("ttft_ms")
            is not None
        ),
        "itl": (
            data.get("avg_itl_ms")
            is not None
        ),
        "prefill_decode": (
            data.get("prefill_ms")
            is not None
            and data.get("decode_ms")
            is not None
        ),
        "kv_cache": (
            data.get(
                "kv_cache_tokens"
            )
            is not None
            and data.get(
                "kv_cache_memory_bytes"
            )
            is not None
        ),
        "policy_runtime": (
            data.get(
                "kv_policy_applied_count"
            )
            is not None
            and data.get(
                "kv_policy_tokens_before"
            )
            is not None
            and data.get(
                "kv_policy_tokens_after"
            )
            is not None
            and data.get(
                "kv_policy_evicted_tokens"
            )
            is not None
        ),
    }


def send_request(
    base_url: str,
    prompt: str,
    max_tokens: int,
    model: str,
    kv_policy: str,
    kv_policy_config: dict[str, Any],
    request_timeout: float = 120.0,
) -> dict[str, Any]:
    url = (
        f"{base_url.rstrip('/')}"
        "/chat"
    )

    payload = {
        "prompt": prompt,
        "model": model,
        "max_tokens": max_tokens,
        "kv_policy": kv_policy,
        "kv_policy_config": (
            kv_policy_config
        ),
    }

    start = time.perf_counter()

    try:
        response = requests.post(
            url,
            json=payload,
            timeout=request_timeout,
        )

        client_elapsed_ms = round(
            (
                time.perf_counter()
                - start
            )
            * 1000,
            2,
        )

        if response.status_code != 200:
            return {
                "success": False,
                "error": response.text,
                "status_code": (
                    response.status_code
                ),
                "client_elapsed_ms": (
                    client_elapsed_ms
                ),
                "prompt": prompt,
                "requested_max_tokens": (
                    max_tokens
                ),
                "requested_model": model,
                "requested_kv_policy": (
                    kv_policy
                ),
            }

        data = response.json()

        if not isinstance(
            data,
            dict,
        ):
            raise ValueError(
                "response root must "
                "be a JSON object"
            )

        data["success"] = True

        data["status_code"] = (
            response.status_code
        )

        data["client_elapsed_ms"] = (
            client_elapsed_ms
        )

        data["prompt"] = prompt

        data["requested_max_tokens"] = (
            max_tokens
        )

        data["requested_model"] = model

        data["kv_policy"] = data.get(
            "kv_policy",
            kv_policy,
        )

        data["kv_policy_config"] = dict(
            kv_policy_config
        )

        data["metrics_available"] = (
            infer_metric_availability(
                data
            )
        )

        server_latency = data.get(
            "latency_ms"
        )

        if isinstance(
            server_latency,
            (int, float),
        ):
            data[
                "gateway_overhead_ms"
            ] = round(
                max(
                    0.0,
                    client_elapsed_ms
                    - float(
                        server_latency
                    ),
                ),
                4,
            )

        else:
            data[
                "gateway_overhead_ms"
            ] = None

        return data

    except Exception as error:
        client_elapsed_ms = round(
            (
                time.perf_counter()
                - start
            )
            * 1000,
            2,
        )

        return {
            "success": False,
            "error": str(error),
            "status_code": 0,
            "client_elapsed_ms": (
                client_elapsed_ms
            ),
            "prompt": prompt,
            "requested_max_tokens": (
                max_tokens
            ),
            "requested_model": model,
            "requested_kv_policy": (
                kv_policy
            ),
        }


def metric_is_available(
    result: dict[str, Any],
    metric_group: str,
) -> bool:
    availability = result.get(
        "metrics_available"
    )

    if not isinstance(
        availability,
        dict,
    ):
        return True

    return bool(
        availability.get(
            metric_group,
            True,
        )
    )


def summarize(
    results: list[dict[str, Any]],
    total_elapsed_ms: float | None = None,
) -> dict[str, Any]:
    success_results = [
        result
        for result in results
        if result.get("success")
    ]

    error_results = [
        result
        for result in results
        if not result.get("success")
    ]

    def collect(
        field: str,
        metric_group: str | None = None,
    ) -> list[float]:
        values: list[float] = []

        for result in success_results:
            if (
                metric_group is not None
                and not metric_is_available(
                    result,
                    metric_group,
                )
            ):
                continue

            value = result.get(field)

            if value is None:
                continue

            try:
                values.append(
                    float(value)
                )

            except (
                TypeError,
                ValueError,
            ):
                continue

        return values

    server_latency = collect(
        "latency_ms"
    )

    client_latency = collect(
        "client_elapsed_ms"
    )

    gateway_overhead = collect(
        "gateway_overhead_ms"
    )

    ttft = collect(
        "ttft_ms",
        "ttft",
    )

    itl = collect(
        "avg_itl_ms",
        "itl",
    )

    tokens_per_second = collect(
        "tokens_per_second"
    )

    kv_memory = collect(
        "kv_cache_memory_mb",
        "kv_cache",
    )

    kv_tokens = collect(
        "kv_cache_tokens",
        "kv_cache",
    )

    completion_tokens = collect(
        "completion_tokens"
    )

    prompt_tokens = collect(
        "prompt_tokens"
    )

    kv_memory_bytes = collect(
        "kv_cache_memory_bytes",
        "kv_cache",
    )

    policy_tokens_before = collect(
        "kv_policy_tokens_before",
        "policy_runtime",
    )

    policy_tokens_after = collect(
        "kv_policy_tokens_after",
        "policy_runtime",
    )

    policy_evicted_tokens = collect(
        "kv_policy_evicted_tokens",
        "policy_runtime",
    )

    prefill = collect(
        "prefill_ms",
        "prefill_decode",
    )

    decode = collect(
        "decode_ms",
        "prefill_decode",
    )

    duration_seconds = 0.0

    if (
        total_elapsed_ms is not None
        and total_elapsed_ms > 0
    ):
        duration_seconds = (
            total_elapsed_ms
            / 1000.0
        )

    total_completion_tokens = int(
        sum(completion_tokens)
    )

    total_prompt_tokens = int(
        sum(prompt_tokens)
    )

    total_tokens = (
        total_completion_tokens
        + total_prompt_tokens
    )

    request_throughput_rps = 0.0
    success_throughput_rps = 0.0
    output_token_throughput = 0.0
    total_token_throughput = 0.0

    if duration_seconds > 0:
        request_throughput_rps = (
            len(results)
            / duration_seconds
        )

        success_throughput_rps = (
            len(success_results)
            / duration_seconds
        )

        output_token_throughput = (
            total_completion_tokens
            / duration_seconds
        )

        total_token_throughput = (
            total_tokens
            / duration_seconds
        )

    observed_backends = sorted(
        {
            str(
                result.get(
                    "backend"
                )
            )
            for result in success_results
            if result.get(
                "backend"
            )
        }
    )

    observed_models = sorted(
        {
            str(
                result.get(
                    "model"
                )
            )
            for result in success_results
            if result.get(
                "model"
            )
        }
    )

    def availability_count(
        group: str,
    ) -> int:
        return sum(
            1
            for result
            in success_results
            if metric_is_available(
                result,
                group,
            )
        )

    success_count = len(
        success_results
    )

    def availability_record(
        group: str,
    ) -> dict[str, Any]:
        available = (
            availability_count(
                group
            )
        )

        return {
            "available_requests": (
                available
            ),
            "success_requests": (
                success_count
            ),
            "complete": (
                success_count > 0
                and available
                == success_count
            ),
        }

    summary = {
        "request_count": len(results),
        "success_count": (
            success_count
        ),
        "error_count": (
            len(error_results)
        ),
        "error_rate": (
            round(
                len(error_results)
                / len(results),
                4,
            )
            if results
            else 0.0
        ),

        "benchmark_duration_ms": (
            round(
                total_elapsed_ms,
                4,
            )
            if total_elapsed_ms
            is not None
            else None
        ),

        "request_throughput_rps": (
            round(
                request_throughput_rps,
                4,
            )
        ),
        "success_throughput_rps": (
            round(
                success_throughput_rps,
                4,
            )
        ),

        "total_prompt_tokens": (
            total_prompt_tokens
        ),
        "total_completion_tokens": (
            total_completion_tokens
        ),
        "total_tokens": (
            total_tokens
        ),

        "output_token_throughput_tps": (
            round(
                output_token_throughput,
                4,
            )
        ),
        "total_token_throughput_tps": (
            round(
                total_token_throughput,
                4,
            )
        ),

        "avg_latency_ms": (
            round(
                statistics.mean(
                    server_latency
                ),
                4,
            )
            if server_latency
            else None
        ),
        "p50_latency_ms": (
            round(
                percentile(
                    server_latency,
                    50,
                ),
                4,
            )
            if server_latency
            else None
        ),
        "p95_latency_ms": (
            round(
                percentile(
                    server_latency,
                    95,
                ),
                4,
            )
            if server_latency
            else None
        ),
        "p99_latency_ms": (
            round(
                percentile(
                    server_latency,
                    99,
                ),
                4,
            )
            if server_latency
            else None
        ),

        "avg_client_latency_ms": (
            round(
                statistics.mean(
                    client_latency
                ),
                4,
            )
            if client_latency
            else None
        ),
        "p50_client_latency_ms": (
            round(
                percentile(
                    client_latency,
                    50,
                ),
                4,
            )
            if client_latency
            else None
        ),
        "p95_client_latency_ms": (
            round(
                percentile(
                    client_latency,
                    95,
                ),
                4,
            )
            if client_latency
            else None
        ),
        "p99_client_latency_ms": (
            round(
                percentile(
                    client_latency,
                    99,
                ),
                4,
            )
            if client_latency
            else None
        ),

        "avg_gateway_overhead_ms": (
            round(
                statistics.mean(
                    gateway_overhead
                ),
                4,
            )
            if gateway_overhead
            else None
        ),
        "p95_gateway_overhead_ms": (
            round(
                percentile(
                    gateway_overhead,
                    95,
                ),
                4,
            )
            if gateway_overhead
            else None
        ),

        "avg_prefill_ms": (
            round(
                statistics.mean(
                    prefill
                ),
                4,
            )
            if prefill
            else None
        ),
        "avg_decode_ms": (
            round(
                statistics.mean(
                    decode
                ),
                4,
            )
            if decode
            else None
        ),

        "avg_ttft_ms": (
            round(
                statistics.mean(
                    ttft
                ),
                4,
            )
            if ttft
            else None
        ),
        "p50_ttft_ms": (
            round(
                percentile(
                    ttft,
                    50,
                ),
                4,
            )
            if ttft
            else None
        ),
        "p95_ttft_ms": (
            round(
                percentile(
                    ttft,
                    95,
                ),
                4,
            )
            if ttft
            else None
        ),
        "p99_ttft_ms": (
            round(
                percentile(
                    ttft,
                    99,
                ),
                4,
            )
            if ttft
            else None
        ),

        "avg_itl_ms": (
            round(
                statistics.mean(
                    itl
                ),
                4,
            )
            if itl
            else None
        ),

        "avg_tokens_per_second": (
            round(
                statistics.mean(
                    tokens_per_second
                ),
                4,
            )
            if tokens_per_second
            else None
        ),

        "avg_kv_cache_tokens": (
            round(
                statistics.mean(
                    kv_tokens
                ),
                4,
            )
            if kv_tokens
            else None
        ),
        "avg_kv_cache_memory_mb": (
            round(
                statistics.mean(
                    kv_memory
                ),
                6,
            )
            if kv_memory
            else None
        ),
        "avg_kv_cache_memory_bytes": (
            round(
                statistics.mean(
                    kv_memory_bytes
                ),
                4,
            )
            if kv_memory_bytes
            else None
        ),

        "avg_completion_tokens": (
            round(
                statistics.mean(
                    completion_tokens
                ),
                4,
            )
            if completion_tokens
            else None
        ),
        "avg_prompt_tokens": (
            round(
                statistics.mean(
                    prompt_tokens
                ),
                4,
            )
            if prompt_tokens
            else None
        ),

        "avg_policy_tokens_before": (
            round(
                statistics.mean(
                    policy_tokens_before
                ),
                4,
            )
            if policy_tokens_before
            else None
        ),
        "avg_policy_tokens_after": (
            round(
                statistics.mean(
                    policy_tokens_after
                ),
                4,
            )
            if policy_tokens_after
            else None
        ),
        "avg_policy_evicted_tokens": (
            round(
                statistics.mean(
                    policy_evicted_tokens
                ),
                4,
            )
            if policy_evicted_tokens
            else None
        ),

        "observed_backends": (
            observed_backends
        ),
        "observed_models": (
            observed_models
        ),

        "metric_availability": {
            "ttft": (
                availability_record(
                    "ttft"
                )
            ),
            "itl": (
                availability_record(
                    "itl"
                )
            ),
            "prefill_decode": (
                availability_record(
                    "prefill_decode"
                )
            ),
            "kv_cache": (
                availability_record(
                    "kv_cache"
                )
            ),
            "policy_runtime": (
                availability_record(
                    "policy_runtime"
                )
            ),
        },
    }

    return summary


def save_json(
    path: Path,
    data: dict[str, Any],
) -> None:
    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )

        file.write("\n")


def save_csv(
    path: Path,
    results: list[dict[str, Any]],
) -> None:
    if not results:
        return

    fields = [
        "success",
        "status_code",
        "request_id",
        "requested_model",
        "model",
        "backend",
        "device",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "latency_ms",
        "client_elapsed_ms",
        "gateway_overhead_ms",
        "prefill_ms",
        "decode_ms",
        "ttft_ms",
        "avg_itl_ms",
        "tokens_per_second",
        "kv_cache_tokens",
        "kv_cache_memory_bytes",
        "kv_cache_memory_mb",
        "kv_policy",
        "kv_policy_config",
        "kv_policy_applied_count",
        "kv_policy_tokens_before",
        "kv_policy_tokens_after",
        "kv_policy_evicted_tokens",
        "requested_max_tokens",
        "error",
        "prompt",
    ]

    with open(
        path,
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            lineterminator="\n",
        )

        writer.writeheader()

        for result in results:
            row = {
                field: result.get(
                    field,
                    "",
                )
                for field in fields
            }

            writer.writerow(row)


def sanitize_component(
    value: str,
) -> str:
    sanitized = (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace("/", "_")
        .replace(" ", "_")
    )

    return sanitized or "unknown"


def format_metric(
    value: Any,
    suffix: str = "",
) -> str:
    if value is None:
        return "n/a"

    return f"{value}{suffix}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "KVCache-Serve unified "
            "serving benchmark runner"
        )
    )

    parser.add_argument(
        "--base-url",
        default=(
            "http://localhost:18000"
        ),
    )

    parser.add_argument(
        "--workload",
        default=(
            "benchmark/workloads/"
            "short_prompt.json"
        ),
    )

    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--model",
        default="local-llm",
    )

    parser.add_argument(
        "--kv-policy",
        default="noop",
    )

    parser.add_argument(
        "--kv-policy-config",
        default="{}",
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--request-timeout",
        type=float,
        default=120.0,
    )

    parser.add_argument(
        "--output-dir",
        default="benchmark/results",
    )

    args = parser.parse_args()

    try:
        kv_policy_config = (
            parse_json_object(
                args.kv_policy_config
            )
        )

    except ValueError as error:
        parser.error(
            str(error)
        )

    if args.repeat <= 0:
        parser.error(
            "repeat must be positive"
        )

    if args.concurrency <= 0:
        parser.error(
            "concurrency must be positive"
        )

    if args.max_tokens <= 0:
        parser.error(
            "max-tokens must be positive"
        )

    if args.warmup < 0:
        parser.error(
            "warmup cannot be negative"
        )

    if args.request_timeout <= 0:
        parser.error(
            "request-timeout "
            "must be positive"
        )

    workload = load_workload(
        args.workload
    )

    prompts = workload["prompts"]

    if not prompts:
        parser.error(
            "workload must contain "
            "at least one prompt"
        )

    tasks: list[str] = []

    for _ in range(
        args.repeat
    ):
        for prompt in prompts:
            tasks.append(
                prompt
            )

    print(
        "========== "
        "KVCache-Serve Serving Benchmark "
        "=========="
    )

    print(
        f"Base URL:       "
        f"{args.base_url}"
    )

    print(
        f"Workload:       "
        f"{workload.get('name')}"
    )

    print(
        f"Requests:       "
        f"{len(tasks)}"
    )

    print(
        f"Concurrency:    "
        f"{args.concurrency}"
    )

    print(
        f"Max tokens:     "
        f"{args.max_tokens}"
    )

    print(
        f"Model selector: "
        f"{args.model}"
    )

    print(
        f"KV policy:      "
        f"{args.kv_policy}"
    )

    print(
        "Policy config:  "
        + json.dumps(
            kv_policy_config,
            ensure_ascii=False,
        )
    )

    print(
        f"Warmup:         "
        f"{args.warmup}"
    )

    print(
        f"Timeout:        "
        f"{args.request_timeout}s"
    )

    print(
        "================================"
        "====================="
    )

    for warmup_index in range(
        args.warmup
    ):
        warmup_result = send_request(
            args.base_url,
            prompts[0],
            args.max_tokens,
            args.model,
            args.kv_policy,
            kv_policy_config,
            args.request_timeout,
        )

        if not warmup_result.get(
            "success"
        ):
            raise RuntimeError(
                "warmup request failed: "
                + str(
                    warmup_result.get(
                        "error"
                    )
                )
            )

        print(
            "[WARMUP] "
            f"{warmup_index + 1}/"
            f"{args.warmup} "
            "client="
            f"{warmup_result.get(
                'client_elapsed_ms'
            )}ms"
        )

    started_at = (
        datetime.now()
        .strftime(
            "%Y%m%d_%H%M%S"
        )
    )

    bench_start = (
        time.perf_counter()
    )

    results: list[
        dict[str, Any]
    ] = []

    with ThreadPoolExecutor(
        max_workers=args.concurrency
    ) as executor:
        futures = [
            executor.submit(
                send_request,
                args.base_url,
                prompt,
                args.max_tokens,
                args.model,
                args.kv_policy,
                kv_policy_config,
                args.request_timeout,
            )
            for prompt in tasks
        ]

        for future in as_completed(
            futures
        ):
            result = future.result()

            results.append(
                result
            )

            if result.get(
                "success"
            ):
                availability = (
                    result.get(
                        "metrics_available",
                        {},
                    )
                )

                ttft_value = (
                    result.get(
                        "ttft_ms"
                    )
                    if availability.get(
                        "ttft",
                        True,
                    )
                    else None
                )

                kv_value = (
                    result.get(
                        "kv_cache_memory_mb"
                    )
                    if availability.get(
                        "kv_cache",
                        True,
                    )
                    else None
                )

                print(
                    "[OK] "
                    f"backend="
                    f"{result.get('backend')} "
                    f"client="
                    f"{format_metric(
                        result.get(
                            'client_elapsed_ms'
                        ),
                        'ms',
                    )} "
                    f"server="
                    f"{format_metric(
                        result.get(
                            'latency_ms'
                        ),
                        'ms',
                    )} "
                    f"ttft="
                    f"{format_metric(
                        ttft_value,
                        'ms',
                    )} "
                    f"kv="
                    f"{format_metric(
                        kv_value,
                        'MB',
                    )}"
                )

            else:
                print(
                    "[ERR] "
                    f"{result.get('error')}"
                )

    total_elapsed_ms = round(
        (
            time.perf_counter()
            - bench_start
        )
        * 1000,
        4,
    )

    summary = summarize(
        results,
        total_elapsed_ms=(
            total_elapsed_ms
        ),
    )

    output = {
        "benchmark": {
            "schema_version": "2.0",
            "workload": (
                workload.get("name")
            ),
            "base_url": args.base_url,
            "repeat": args.repeat,
            "concurrency": (
                args.concurrency
            ),
            "max_tokens": (
                args.max_tokens
            ),
            "model": args.model,
            "kv_policy": (
                args.kv_policy
            ),
            "kv_policy_config": (
                kv_policy_config
            ),
            "warmup": args.warmup,
            "request_timeout": (
                args.request_timeout
            ),
            "started_at": started_at,
            "total_elapsed_ms": (
                total_elapsed_ms
            ),
        },
        "summary": summary,
        "results": results,
    }

    result_dir = Path(
        args.output_dir
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    policy_name = (
        sanitize_component(
            args.kv_policy
        )
    )

    model_name = (
        sanitize_component(
            args.model
        )
    )

    workload_name = (
        sanitize_component(
            str(
                workload.get(
                    "name",
                    "workload",
                )
            )
        )
    )

    result_prefix = (
        f"benchmark_"
        f"{workload_name}_"
        f"{model_name}_"
        f"{policy_name}_"
        f"{started_at}"
    )

    json_path = (
        result_dir
        / f"{result_prefix}.json"
    )

    csv_path = (
        result_dir
        / f"{result_prefix}.csv"
    )

    save_json(
        json_path,
        output,
    )

    save_csv(
        csv_path,
        results,
    )

    print()
    print(
        "========== Summary =========="
    )

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
    )

    print(
        "============================="
    )

    print(
        f"JSON saved to: {json_path}"
    )

    print(
        f"CSV saved to:  {csv_path}"
    )


if __name__ == "__main__":
    main()