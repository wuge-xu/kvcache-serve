import time
from typing import Any

import requests

from app.config.settings import (
    VLLM_API_KEY,
    VLLM_BASE_URL,
    VLLM_MODEL,
    VLLM_TIMEOUT_SECONDS,
)
from app.inference.backend import (
    GenerationRequest,
    InferenceBackend,
)
from app.inference.result import GenerationResult


class VLLMBackend(InferenceBackend):
    name = "vllm"

    supported_kv_policies = frozenset(
        {
            "noop",
            "full",
        }
    )

    def __init__(
        self,
        base_url: str = VLLM_BASE_URL,
        model: str = VLLM_MODEL,
        timeout_seconds: float = VLLM_TIMEOUT_SECONDS,
        api_key: str = VLLM_API_KEY,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model.strip()
        self.timeout_seconds = timeout_seconds
        self.api_key = api_key.strip()

        if self.timeout_seconds <= 0:
            raise ValueError(
                "vLLM timeout must be positive"
            )

    @property
    def chat_completions_url(self) -> str:
        return (
            f"{self.base_url}"
            "/v1/chat/completions"
        )

    @property
    def configured(self) -> bool:
        return bool(
            self.base_url
            and self.model
        )

    def build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
        }

        if self.api_key:
            headers["Authorization"] = (
                f"Bearer {self.api_key}"
            )

        return headers

    def build_messages(
        self,
        request: GenerationRequest,
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []

        if request.system_prompt:
            messages.append(
                {
                    "role": "system",
                    "content": request.system_prompt,
                }
            )

        messages.append(
            {
                "role": "user",
                "content": request.prompt,
            }
        )

        return messages

    def build_payload(
        self,
        request: GenerationRequest,
    ) -> dict[str, Any]:
        if not self.model:
            raise RuntimeError(
                "VLLM_MODEL is not configured"
            )

        if (
            request.kv_policy
            not in self.supported_kv_policies
        ):
            supported = ", ".join(
                sorted(
                    self.supported_kv_policies
                )
            )

            raise ValueError(
                "vLLM backend does not support "
                f"KV Cache policy "
                f"'{request.kv_policy}'. "
                f"Supported policies: {supported}"
            )

        return {
            "model": self.model,
            "messages": self.build_messages(
                request
            ),
            "max_tokens": request.max_tokens,
            "temperature": 0,
            "stream": False,
        }

    @staticmethod
    def parse_usage(
        payload: dict[str, Any],
    ) -> tuple[int, int, int]:
        usage = payload.get("usage")

        if not isinstance(usage, dict):
            raise ValueError(
                "vLLM response is missing usage"
            )

        try:
            prompt_tokens = int(
                usage["prompt_tokens"]
            )
            completion_tokens = int(
                usage["completion_tokens"]
            )
            total_tokens = int(
                usage["total_tokens"]
            )
        except (
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ValueError(
                "vLLM response contains "
                "invalid usage"
            ) from error

        if (
            prompt_tokens < 0
            or completion_tokens < 0
            or total_tokens < 0
        ):
            raise ValueError(
                "vLLM token usage cannot "
                "be negative"
            )

        if (
            total_tokens
            != prompt_tokens
            + completion_tokens
        ):
            raise ValueError(
                "vLLM total token count "
                "is inconsistent"
            )

        return (
            prompt_tokens,
            completion_tokens,
            total_tokens,
        )

    @staticmethod
    def parse_answer(
        payload: dict[str, Any],
    ) -> str:
        choices = payload.get("choices")

        if (
            not isinstance(choices, list)
            or not choices
        ):
            raise ValueError(
                "vLLM response is missing choices"
            )

        first_choice = choices[0]

        if not isinstance(
            first_choice,
            dict,
        ):
            raise ValueError(
                "vLLM response choice is invalid"
            )

        message = first_choice.get(
            "message"
        )

        if not isinstance(
            message,
            dict,
        ):
            raise ValueError(
                "vLLM response is missing message"
            )

        content = message.get("content")

        if not isinstance(
            content,
            str,
        ):
            raise ValueError(
                "vLLM response content "
                "must be a string"
            )

        answer = content.strip()

        if not answer:
            return (
                "(vLLM 没有生成可见文本)"
            )

        return answer

    def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        payload = self.build_payload(
            request
        )

        request_start = time.perf_counter()

        try:
            response = requests.post(
                self.chat_completions_url,
                headers=self.build_headers(),
                json=payload,
                timeout=self.timeout_seconds,
            )

            response.raise_for_status()

        except requests.Timeout as error:
            raise RuntimeError(
                "vLLM request timed out after "
                f"{self.timeout_seconds}s"
            ) from error

        except requests.RequestException as error:
            raise RuntimeError(
                "vLLM request failed: "
                f"{error}"
            ) from error

        latency_ms = round(
            (
                time.perf_counter()
                - request_start
            )
            * 1000,
            2,
        )

        try:
            response_payload = response.json()

            if not isinstance(
                response_payload,
                dict,
            ):
                raise ValueError(
                    "vLLM response root "
                    "must be an object"
                )

            answer = self.parse_answer(
                response_payload
            )

            (
                prompt_tokens,
                completion_tokens,
                total_tokens,
            ) = self.parse_usage(
                response_payload
            )

        except (
            ValueError,
            TypeError,
        ) as error:
            raise RuntimeError(
                "invalid vLLM response: "
                f"{error}"
            ) from error

        if latency_ms > 0:
            tokens_per_second = round(
                completion_tokens
                / (
                    latency_ms
                    / 1000
                ),
                2,
            )
        else:
            tokens_per_second = 0.0

        response_model = (
            response_payload.get("model")
            or self.model
        )

        return GenerationResult(
            request_id=request.request_id,

            answer=answer,
            model=str(response_model),
            backend=self.name,
            device="remote-vllm",

            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,

            latency_ms=latency_ms,

            prefill_ms=0.0,
            decode_ms=0.0,
            ttft_ms=0.0,
            avg_itl_ms=0.0,
            tokens_per_second=(
                tokens_per_second
            ),

            kv_cache_tokens=0,
            kv_cache_memory_bytes=0,
            kv_cache_memory_mb=0.0,

            kv_policy=request.kv_policy,
            kv_policy_applied_count=0,
            kv_policy_tokens_before=0,
            kv_policy_tokens_after=0,
            kv_policy_evicted_tokens=0,
        )


vllm_backend = VLLMBackend()