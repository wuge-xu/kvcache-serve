import unittest
from unittest.mock import Mock, patch

import requests

from app.inference.backend import (
    GenerationRequest,
)
from app.inference.vllm_backend import (
    VLLMBackend,
)


def build_request(
    kv_policy: str = "noop",
) -> GenerationRequest:
    return GenerationRequest(
        request_id="vllm-test-request",
        prompt="Explain KV Cache.",
        system_prompt="Be concise.",
        max_tokens=32,
        kv_policy=kv_policy,
        kv_policy_config={},
    )


def build_response() -> Mock:
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "Qwen-Test",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": (
                        "KV Cache stores "
                        "attention states."
                    ),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 6,
            "total_tokens": 16,
        },
    }
    return response


class VLLMBackendConfigurationTests(
    unittest.TestCase
):
    def test_builds_chat_completion_url(
        self,
    ):
        backend = VLLMBackend(
            base_url=(
                "http://vllm:8000/"
            ),
            model="Qwen-Test",
        )

        self.assertEqual(
            backend.chat_completions_url,
            (
                "http://vllm:8000"
                "/v1/chat/completions"
            ),
        )

    def test_reports_configured_state(
        self,
    ):
        configured = VLLMBackend(
            model="Qwen-Test"
        )

        unconfigured = VLLMBackend(
            model=""
        )

        self.assertTrue(
            configured.configured
        )
        self.assertFalse(
            unconfigured.configured
        )

    def test_rejects_non_positive_timeout(
        self,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "timeout must be positive",
        ):
            VLLMBackend(
                model="Qwen-Test",
                timeout_seconds=0,
            )

    def test_adds_api_key_when_configured(
        self,
    ):
        backend = VLLMBackend(
            model="Qwen-Test",
            api_key="secret-token",
        )

        self.assertEqual(
            backend.build_headers()[
                "Authorization"
            ],
            "Bearer secret-token",
        )


class VLLMBackendPayloadTests(
    unittest.TestCase
):
    def test_builds_openai_chat_payload(
        self,
    ):
        backend = VLLMBackend(
            model="Qwen-Test"
        )

        payload = backend.build_payload(
            build_request()
        )

        self.assertEqual(
            payload["model"],
            "Qwen-Test",
        )
        self.assertEqual(
            payload["max_tokens"],
            32,
        )
        self.assertEqual(
            payload["temperature"],
            0,
        )
        self.assertFalse(
            payload["stream"]
        )

        self.assertEqual(
            payload["messages"],
            [
                {
                    "role": "system",
                    "content": (
                        "Be concise."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Explain KV Cache."
                    ),
                },
            ],
        )

    def test_omits_missing_system_prompt(
        self,
    ):
        backend = VLLMBackend(
            model="Qwen-Test"
        )

        request = build_request()
        request.system_prompt = None

        messages = (
            backend.build_messages(
                request
            )
        )

        self.assertEqual(
            messages,
            [
                {
                    "role": "user",
                    "content": (
                        "Explain KV Cache."
                    ),
                }
            ],
        )

    def test_rejects_missing_model(
        self,
    ):
        backend = VLLMBackend(
            model=""
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "VLLM_MODEL is not configured",
        ):
            backend.build_payload(
                build_request()
            )

    def test_accepts_full_policy(
        self,
    ):
        backend = VLLMBackend(
            model="Qwen-Test"
        )

        payload = backend.build_payload(
            build_request(
                kv_policy="full"
            )
        )

        self.assertEqual(
            payload["model"],
            "Qwen-Test",
        )

    def test_rejects_local_sliding_policy(
        self,
    ):
        backend = VLLMBackend(
            model="Qwen-Test"
        )

        with self.assertRaisesRegex(
            ValueError,
            "does not support KV Cache policy",
        ):
            backend.build_payload(
                build_request(
                    kv_policy=(
                        "sliding_window"
                    )
                )
            )


class VLLMBackendResponseTests(
    unittest.TestCase
):
    @patch(
        "app.inference.vllm_backend."
        "requests.post"
    )
    def test_maps_chat_completion_response(
        self,
        post,
    ):
        post.return_value = (
            build_response()
        )

        backend = VLLMBackend(
            base_url=(
                "http://vllm:8000"
            ),
            model="Qwen-Test",
            timeout_seconds=15,
        )

        result = backend.generate(
            build_request()
        )

        self.assertEqual(
            result.request_id,
            "vllm-test-request",
        )
        self.assertEqual(
            result.answer,
            (
                "KV Cache stores "
                "attention states."
            ),
        )
        self.assertEqual(
            result.model,
            "Qwen-Test",
        )
        self.assertEqual(
            result.backend,
            "vllm",
        )
        self.assertEqual(
            result.device,
            "remote-vllm",
        )

        self.assertEqual(
            result.prompt_tokens,
            10,
        )
        self.assertEqual(
            result.completion_tokens,
            6,
        )
        self.assertEqual(
            result.total_tokens,
            16,
        )

        self.assertGreaterEqual(
            result.latency_ms,
            0,
        )

        self.assertEqual(
            result.prefill_ms,
            0.0,
        )
        self.assertEqual(
            result.ttft_ms,
            0.0,
        )
        self.assertEqual(
            result.kv_cache_tokens,
            0,
        )

        post.assert_called_once()

        call = post.call_args

        self.assertEqual(
            call.args[0],
            (
                "http://vllm:8000"
                "/v1/chat/completions"
            ),
        )
        self.assertEqual(
            call.kwargs["timeout"],
            15,
        )

    @patch(
        "app.inference.vllm_backend."
        "requests.post"
    )
    def test_maps_timeout_error(
        self,
        post,
    ):
        post.side_effect = (
            requests.Timeout(
                "simulated timeout"
            )
        )

        backend = VLLMBackend(
            model="Qwen-Test",
            timeout_seconds=3,
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "timed out after 3s",
        ):
            backend.generate(
                build_request()
            )

    @patch(
        "app.inference.vllm_backend."
        "requests.post"
    )
    def test_maps_request_error(
        self,
        post,
    ):
        post.side_effect = (
            requests.ConnectionError(
                "connection refused"
            )
        )

        backend = VLLMBackend(
            model="Qwen-Test"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "vLLM request failed",
        ):
            backend.generate(
                build_request()
            )

    @patch(
        "app.inference.vllm_backend."
        "requests.post"
    )
    def test_rejects_missing_usage(
        self,
        post,
    ):
        response = build_response()

        payload = (
            response.json.return_value
        )
        payload.pop("usage")

        post.return_value = response

        backend = VLLMBackend(
            model="Qwen-Test"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "missing usage",
        ):
            backend.generate(
                build_request()
            )

    @patch(
        "app.inference.vllm_backend."
        "requests.post"
    )
    def test_rejects_invalid_choices(
        self,
        post,
    ):
        response = build_response()

        response.json.return_value[
            "choices"
        ] = []

        post.return_value = response

        backend = VLLMBackend(
            model="Qwen-Test"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "missing choices",
        ):
            backend.generate(
                build_request()
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)