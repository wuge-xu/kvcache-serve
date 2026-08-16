import argparse
import csv
import json
import statistics
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import requests


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None

    ordered = sorted(values)
    index = int(round((p / 100.0) * (len(ordered) - 1)))
    return ordered[index]


def load_workload(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    prompts = data.get("prompts")

    if not isinstance(prompts, list):
        raise ValueError("workload.prompts must be a list")

    normalized = [
        str(prompt)
        for prompt in prompts
        if str(prompt).strip()
    ]

    if not normalized:
        raise ValueError("workload contains no prompts")

    return normalized


def make_prompt(prompt: str, unique_prefix: bool) -> str:
    if not unique_prefix:
        return prompt

    tag = uuid.uuid4().hex

    return f"[{tag}] {prompt}"


def send_stream_request(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    request_timeout: float,
    request_index: int,
) -> dict[str, Any]:
    url = (
        f"{base_url.rstrip('/')}"
        "/v1/chat/completions"
    )

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {
            "include_usage": True,
        },
        "chat_template_kwargs": {
            "enable_thinking": False,
        },
    }

    started_at = time.perf_counter()

    first_content_at: float | None = None
    done_at: float | None = None

    content_chunks: list[str] = []
    content_chunk_times: list[float] = []

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None

    try:
        with requests.post(
            url,
            json=payload,
            stream=True,
            timeout=(5.0, request_timeout),
        ) as response:
            status_code = response.status_code

            if status_code != 200:
                return {
                    "success": False,
                    "request_index": request_index,
                    "status_code": status_code,
                    "error": response.text,
                    "prompt": prompt,
                }

            for raw_line in response.iter_lines(
                chunk_size=128,
                decode_unicode=True,
            ):
                received_at = time.perf_counter()

                if not raw_line:
                    continue

                line = raw_line.strip()

                if not line.startswith("data:"):
                    continue

                data_text = line[5:].strip()

                if data_text == "[DONE]":
                    done_at = received_at
                    break

                try:
                    event = json.loads(data_text)
                except json.JSONDecodeError:
                    continue

                usage = event.get("usage")

                if isinstance(usage, dict):
                    prompt_tokens = usage.get(
                        "prompt_tokens",
                        prompt_tokens,
                    )
                    completion_tokens = usage.get(
                        "completion_tokens",
                        completion_tokens,
                    )
                    total_tokens = usage.get(
                        "total_tokens",
                        total_tokens,
                    )

                choices = event.get("choices")

                if not isinstance(choices, list) or not choices:
                    continue

                choice = choices[0]

                current_finish_reason = choice.get(
                    "finish_reason"
                )

                if current_finish_reason is not None:
                    finish_reason = str(
                        current_finish_reason
                    )

                delta = choice.get("delta")

                if not isinstance(delta, dict):
                    continue

                content = delta.get("content")

                if not isinstance(content, str):
                    continue

                if not content:
                    continue

                if first_content_at is None:
                    first_content_at = received_at

                content_chunks.append(content)
                content_chunk_times.append(received_at)

        if done_at is None:
            done_at = time.perf_counter()

        e2e_ms = (
            done_at - started_at
        ) * 1000.0

        ttft_ms: float | None = None

        if first_content_at is not None:
            ttft_ms = (
                first_content_at - started_at
            ) * 1000.0

        chunk_intervals_ms = [
            (
                current - previous
            ) * 1000.0
            for previous, current in zip(
                content_chunk_times,
                content_chunk_times[1:],
            )
        ]

        avg_chunk_itl_ms = (
            statistics.mean(chunk_intervals_ms)
            if chunk_intervals_ms
            else None
        )

        client_tpot_ms: float | None = None

        if (
            ttft_ms is not None
            and completion_tokens is not None
            and completion_tokens > 1
        ):
            client_tpot_ms = (
                e2e_ms - ttft_ms
            ) / (
                completion_tokens - 1
            )

        client_decode_tps: float | None = None

        if (
            client_tpot_ms is not None
            and client_tpot_ms > 0
        ):
            client_decode_tps = (
                1000.0 / client_tpot_ms
            )

        return {
            "success": True,
            "request_index": request_index,
            "status_code": 200,
            "model": model,
            "prompt": prompt,
            "requested_max_tokens": max_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "finish_reason": finish_reason,
            "ttft_ms": (
                round(ttft_ms, 4)
                if ttft_ms is not None
                else None
            ),
            "e2e_ms": round(e2e_ms, 4),
            "client_tpot_ms": (
                round(client_tpot_ms, 4)
                if client_tpot_ms is not None
                else None
            ),
            "client_decode_tps": (
                round(client_decode_tps, 4)
                if client_decode_tps is not None
                else None
            ),
            "avg_chunk_itl_ms": (
                round(avg_chunk_itl_ms, 4)
                if avg_chunk_itl_ms is not None
                else None
            ),
            "content_chunk_count": len(
                content_chunks
            ),
            "answer": "".join(content_chunks),
            "error": None,
        }

    except Exception as error:
        elapsed_ms = (
            time.perf_counter()
            - started_at
        ) * 1000.0

        return {
            "success": False,
            "request_index": request_index,
            "status_code": 0,
            "e2e_ms": round(elapsed_ms, 4),
            "error": str(error),
            "prompt": prompt,
        }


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
            values.append(float(value))
        except (TypeError, ValueError):
            continue

    return values


def summarize(
    results: list[dict[str, Any]],
    elapsed_seconds: float,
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

    completion_tokens = collect_float(
        successes,
        "completion_tokens",
    )

    prompt_tokens = collect_float(
        successes,
        "prompt_tokens",
    )

    total_completion_tokens = int(
        sum(completion_tokens)
    )

    total_prompt_tokens = int(
        sum(prompt_tokens)
    )

    def mean_or_none(
        values: list[float],
    ) -> float | None:
        if not values:
            return None

        return round(
            statistics.mean(values),
            4,
        )

    def pct(
        values: list[float],
        p: float,
    ) -> float | None:
        value = percentile(values, p)

        if value is None:
            return None

        return round(value, 4)

    return {
        "request_count": len(results),
        "success_count": len(successes),
        "error_count": len(errors),
        "error_rate": (
            round(
                len(errors) / len(results),
                4,
            )
            if results
            else 0.0
        ),
        "benchmark_duration_seconds": round(
            elapsed_seconds,
            4,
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
        "avg_ttft_ms": mean_or_none(ttft),
        "p50_ttft_ms": pct(ttft, 50),
        "p95_ttft_ms": pct(ttft, 95),
        "p99_ttft_ms": pct(ttft, 99),
        "avg_e2e_ms": mean_or_none(e2e),
        "p50_e2e_ms": pct(e2e, 50),
        "p95_e2e_ms": pct(e2e, 95),
        "p99_e2e_ms": pct(e2e, 99),
        "avg_client_tpot_ms": (
            mean_or_none(tpot)
        ),
        "p50_client_tpot_ms": (
            pct(tpot, 50)
        ),
        "p95_client_tpot_ms": (
            pct(tpot, 95)
        ),
        "avg_chunk_itl_ms": (
            mean_or_none(chunk_itl)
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
                "to equal token-level ITL"
            ),
        },
    }


def save_csv(
    path: Path,
    results: list[dict[str, Any]],
) -> None:
    fields = [
        "success",
        "request_index",
        "status_code",
        "model",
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
        "prompt",
        "answer",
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
        )

        writer.writeheader()

        for result in results:
            writer.writerow(
                {
                    field: result.get(field, "")
                    for field in fields
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Streaming vLLM benchmark "
            "for TTFT and serving latency"
        )
    )

    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
    )

    parser.add_argument(
        "--model",
        default="Qwen3-1.7B",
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
        "--limit",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--request-timeout",
        type=float,
        default=120.0,
    )

    parser.add_argument(
        "--output-dir",
        default=(
            "/root/autodl-tmp/"
            "kvcache-gpu/results"
        ),
    )

    parser.add_argument(
        "--no-unique-prefix",
        action="store_true",
    )

    args = parser.parse_args()

    prompts = load_workload(
        args.workload
    )

    if args.limit > 0:
        prompts = prompts[: args.limit]

    benchmark_prompts = [
        prompt
        for _ in range(args.repeat)
        for prompt in prompts
    ]

    unique_prefix = (
        not args.no_unique_prefix
    )

    print(
        "===== STREAMING BENCHMARK ====="
    )
    print(
        f"model={args.model}"
    )
    print(
        f"concurrency={args.concurrency}"
    )
    print(
        f"requests={len(benchmark_prompts)}"
    )
    print(
        f"max_tokens={args.max_tokens}"
    )
    print(
        f"unique_prefix={unique_prefix}"
    )

    if args.warmup > 0:
        print(
            f"warmup={args.warmup}"
        )

        for index in range(args.warmup):
            send_stream_request(
                base_url=args.base_url,
                model=args.model,
                prompt=make_prompt(
                    prompts[
                        index % len(prompts)
                    ],
                    unique_prefix,
                ),
                max_tokens=args.max_tokens,
                request_timeout=(
                    args.request_timeout
                ),
                request_index=-(index + 1),
            )

    started_at = time.perf_counter()

    results: list[
        dict[str, Any]
    ] = []

    with ThreadPoolExecutor(
        max_workers=args.concurrency
    ) as executor:
        futures = []

        for index, base_prompt in enumerate(
            benchmark_prompts
        ):
            prompt = make_prompt(
                base_prompt,
                unique_prefix,
            )

            futures.append(
                executor.submit(
                    send_stream_request,
                    args.base_url,
                    args.model,
                    prompt,
                    args.max_tokens,
                    args.request_timeout,
                    index,
                )
            )

        for future in as_completed(futures):
            results.append(
                future.result()
            )

    elapsed_seconds = (
        time.perf_counter()
        - started_at
    )

    results.sort(
        key=lambda item: item.get(
            "request_index",
            0,
        )
    )

    summary = summarize(
        results,
        elapsed_seconds,
    )

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    stem = (
        f"streaming_qwen3_1_7b_"
        f"c{args.concurrency}_"
        f"{timestamp}"
    )

    json_path = (
        output_dir
        / f"{stem}.json"
    )

    csv_path = (
        output_dir
        / f"{stem}.csv"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "schema_version": "1.0",
                "configuration": {
                    "base_url": args.base_url,
                    "model": args.model,
                    "workload": args.workload,
                    "repeat": args.repeat,
                    "limit": args.limit,
                    "concurrency": (
                        args.concurrency
                    ),
                    "max_tokens": (
                        args.max_tokens
                    ),
                    "warmup": args.warmup,
                    "thinking_enabled": False,
                    "unique_prefix": (
                        unique_prefix
                    ),
                },
                "summary": summary,
                "results": results,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

        file.write("\n")

    save_csv(
        csv_path,
        results,
    )

    print()
    print("===== SUMMARY =====")
    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
    )

    print()
    print(
        f"JSON={json_path}"
    )
    print(
        f"CSV={csv_path}"
    )


if __name__ == "__main__":
    main()