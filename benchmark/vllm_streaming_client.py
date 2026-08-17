from __future__ import annotations

import json
import statistics
import time
from typing import Any

import requests


DEFAULT_CONNECT_TIMEOUT_SECONDS = 5.0
DEFAULT_STREAM_CHUNK_SIZE = 128


def build_chat_completion_payload(
    *,
    model: str,
    prompt: str,
    max_tokens: int,
    min_tokens: int | None = None,
    ignore_eos: bool = False,
    temperature: float = 0.0,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    if max_tokens <= 0:
        raise ValueError(
            "max_tokens must be positive"
        )

    if min_tokens is not None:
        if min_tokens < 0:
            raise ValueError(
                "min_tokens must not be negative"
            )

        if min_tokens > max_tokens:
            raise ValueError(
                "min_tokens must not exceed max_tokens"
            )

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {
            "include_usage": True,
        },
        "chat_template_kwargs": {
            "enable_thinking": enable_thinking,
        },
    }

    if min_tokens is not None:
        payload["min_tokens"] = min_tokens

    if ignore_eos:
        payload["ignore_eos"] = True

    return payload


def send_stream_request(
    *,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    request_timeout: float,
    request_index: int,
    min_tokens: int | None = None,
    ignore_eos: bool = False,
    temperature: float = 0.0,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    if request_timeout <= 0:
        raise ValueError(
            "request_timeout must be positive"
        )

    url = (
        f"{base_url.rstrip('/')}"
        "/v1/chat/completions"
    )

    payload = build_chat_completion_payload(
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        min_tokens=min_tokens,
        ignore_eos=ignore_eos,
        temperature=temperature,
        enable_thinking=enable_thinking,
    )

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
            timeout=(
                DEFAULT_CONNECT_TIMEOUT_SECONDS,
                request_timeout,
            ),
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
                chunk_size=DEFAULT_STREAM_CHUNK_SIZE,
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

                if (
                    not isinstance(choices, list)
                    or not choices
                ):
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
                content_chunk_times.append(
                    received_at
                )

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
            statistics.mean(
                chunk_intervals_ms
            )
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
            "requested_max_tokens": (
                max_tokens
            ),
            "requested_min_tokens": (
                min_tokens
            ),
            "ignore_eos": ignore_eos,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": (
                completion_tokens
            ),
            "total_tokens": total_tokens,
            "finish_reason": finish_reason,
            "ttft_ms": (
                round(ttft_ms, 4)
                if ttft_ms is not None
                else None
            ),
            "e2e_ms": round(
                e2e_ms,
                4,
            ),
            "client_tpot_ms": (
                round(
                    client_tpot_ms,
                    4,
                )
                if client_tpot_ms is not None
                else None
            ),
            "client_decode_tps": (
                round(
                    client_decode_tps,
                    4,
                )
                if client_decode_tps is not None
                else None
            ),
            "avg_chunk_itl_ms": (
                round(
                    avg_chunk_itl_ms,
                    4,
                )
                if avg_chunk_itl_ms is not None
                else None
            ),
            "content_chunk_count": len(
                content_chunks
            ),
            "answer": "".join(
                content_chunks
            ),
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
            "e2e_ms": round(
                elapsed_ms,
                4,
            ),
            "error": str(error),
            "prompt": prompt,
        }
