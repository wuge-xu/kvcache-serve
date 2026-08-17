import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLIENT_PATH = (
    PROJECT_ROOT
    / "benchmark"
    / "vllm_streaming_client.py"
)


def load_client_module():
    module_name = (
        "kvcache_vllm_streaming_client_test_module"
    )

    spec = importlib.util.spec_from_file_location(
        module_name,
        CLIENT_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "failed to load vLLM streaming client"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[module_name] = module

    spec.loader.exec_module(module)

    return module


client = load_client_module()


class FakeResponse:
    def __init__(
        self,
        *,
        status_code=200,
        lines=None,
        text="",
    ):
        self.status_code = status_code
        self.lines = (
            list(lines)
            if lines is not None
            else []
        )
        self.text = text

        self.iter_lines_calls = []

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type,
        exc,
        traceback,
    ):
        return False

    def iter_lines(
        self,
        *,
        chunk_size,
        decode_unicode,
    ):
        self.iter_lines_calls.append(
            {
                "chunk_size": chunk_size,
                "decode_unicode": (
                    decode_unicode
                ),
            }
        )

        yield from self.lines


class PayloadTests(
    unittest.TestCase
):
    def test_builds_phase4_payload(
        self,
    ):
        payload = (
            client.build_chat_completion_payload(
                model="Qwen-Test",
                prompt="long prompt",
                max_tokens=256,
                min_tokens=256,
                ignore_eos=True,
            )
        )

        self.assertEqual(
            payload["model"],
            "Qwen-Test",
        )

        self.assertEqual(
            payload["messages"],
            [
                {
                    "role": "user",
                    "content": "long prompt",
                }
            ],
        )

        self.assertEqual(
            payload["temperature"],
            0.0,
        )

        self.assertEqual(
            payload["max_tokens"],
            256,
        )

        self.assertEqual(
            payload["min_tokens"],
            256,
        )

        self.assertTrue(
            payload["ignore_eos"]
        )

        self.assertTrue(
            payload["stream"]
        )

        self.assertTrue(
            payload[
                "stream_options"
            ][
                "include_usage"
            ]
        )

        self.assertFalse(
            payload[
                "chat_template_kwargs"
            ][
                "enable_thinking"
            ]
        )

    def test_omits_optional_phase4_fields(
        self,
    ):
        payload = (
            client.build_chat_completion_payload(
                model="Qwen-Test",
                prompt="prompt",
                max_tokens=64,
            )
        )

        self.assertNotIn(
            "min_tokens",
            payload,
        )

        self.assertNotIn(
            "ignore_eos",
            payload,
        )

    def test_rejects_non_positive_max_tokens(
        self,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "max_tokens must be positive",
        ):
            client.build_chat_completion_payload(
                model="Qwen-Test",
                prompt="prompt",
                max_tokens=0,
            )

    def test_rejects_negative_min_tokens(
        self,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "min_tokens must not be negative",
        ):
            client.build_chat_completion_payload(
                model="Qwen-Test",
                prompt="prompt",
                max_tokens=64,
                min_tokens=-1,
            )

    def test_rejects_min_tokens_above_max(
        self,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "min_tokens must not exceed",
        ):
            client.build_chat_completion_payload(
                model="Qwen-Test",
                prompt="prompt",
                max_tokens=64,
                min_tokens=65,
            )


class StreamingRequestTests(
    unittest.TestCase
):
    def test_parses_stream_and_client_metrics(
        self,
    ):
        response = FakeResponse(
            lines=[
                (
                    'data: {"choices": ['
                    '{"delta": {"content": "A"}, '
                    '"finish_reason": null}]}'
                ),
                (
                    'data: {"choices": ['
                    '{"delta": {"content": "B"}, '
                    '"finish_reason": "stop"}]}'
                ),
                (
                    'data: {"usage": {'
                    '"prompt_tokens": 10, '
                    '"completion_tokens": 2, '
                    '"total_tokens": 12}, '
                    '"choices": []}'
                ),
                "data: [DONE]",
            ],
        )

        perf_counter_values = iter(
            [
                1.0,
                1.1,
                1.2,
                1.25,
                1.3,
            ]
        )

        with patch.object(
            client.requests,
            "post",
            return_value=response,
        ) as post_mock:
            with patch.object(
                client.time,
                "perf_counter",
                side_effect=lambda: next(
                    perf_counter_values
                ),
            ):
                result = (
                    client.send_stream_request(
                        base_url=(
                            "http://127.0.0.1:8000/"
                        ),
                        model="Qwen-Test",
                        prompt="prompt",
                        max_tokens=256,
                        min_tokens=256,
                        ignore_eos=True,
                        request_timeout=120.0,
                        request_index=7,
                    )
                )

        self.assertTrue(
            result["success"]
        )

        self.assertEqual(
            result["request_index"],
            7,
        )

        self.assertEqual(
            result["prompt_tokens"],
            10,
        )

        self.assertEqual(
            result["completion_tokens"],
            2,
        )

        self.assertEqual(
            result["total_tokens"],
            12,
        )

        self.assertEqual(
            result["answer"],
            "AB",
        )

        self.assertEqual(
            result["content_chunk_count"],
            2,
        )

        self.assertEqual(
            result["finish_reason"],
            "stop",
        )

        self.assertAlmostEqual(
            result["ttft_ms"],
            100.0,
            places=3,
        )

        self.assertAlmostEqual(
            result["e2e_ms"],
            300.0,
            places=3,
        )

        self.assertAlmostEqual(
            result["avg_chunk_itl_ms"],
            100.0,
            places=3,
        )

        self.assertAlmostEqual(
            result["client_tpot_ms"],
            200.0,
            places=3,
        )

        self.assertAlmostEqual(
            result["client_decode_tps"],
            5.0,
            places=3,
        )

        self.assertEqual(
            result["requested_max_tokens"],
            256,
        )

        self.assertEqual(
            result["requested_min_tokens"],
            256,
        )

        self.assertTrue(
            result["ignore_eos"]
        )

        self.assertEqual(
            response.iter_lines_calls,
            [
                {
                    "chunk_size": 128,
                    "decode_unicode": True,
                }
            ],
        )

        called_url = (
            post_mock.call_args.args[0]
        )

        self.assertEqual(
            called_url,
            (
                "http://127.0.0.1:8000"
                "/v1/chat/completions"
            ),
        )

        called_payload = (
            post_mock.call_args.kwargs[
                "json"
            ]
        )

        self.assertEqual(
            called_payload["min_tokens"],
            256,
        )

        self.assertTrue(
            called_payload["ignore_eos"]
        )

    def test_returns_http_error(
        self,
    ):
        response = FakeResponse(
            status_code=503,
            text="service unavailable",
        )

        with patch.object(
            client.requests,
            "post",
            return_value=response,
        ):
            result = (
                client.send_stream_request(
                    base_url=(
                        "http://127.0.0.1:8000"
                    ),
                    model="Qwen-Test",
                    prompt="prompt",
                    max_tokens=64,
                    request_timeout=120.0,
                    request_index=1,
                )
            )

        self.assertFalse(
            result["success"]
        )

        self.assertEqual(
            result["status_code"],
            503,
        )

        self.assertEqual(
            result["error"],
            "service unavailable",
        )

    def test_returns_network_error(
        self,
    ):
        perf_counter_values = iter(
            [
                10.0,
                10.25,
            ]
        )

        with patch.object(
            client.requests,
            "post",
            side_effect=RuntimeError(
                "network failure"
            ),
        ):
            with patch.object(
                client.time,
                "perf_counter",
                side_effect=lambda: next(
                    perf_counter_values
                ),
            ):
                result = (
                    client.send_stream_request(
                        base_url=(
                            "http://127.0.0.1:8000"
                        ),
                        model="Qwen-Test",
                        prompt="prompt",
                        max_tokens=64,
                        request_timeout=120.0,
                        request_index=2,
                    )
                )

        self.assertFalse(
            result["success"]
        )

        self.assertEqual(
            result["status_code"],
            0,
        )

        self.assertEqual(
            result["error"],
            "network failure",
        )

        self.assertAlmostEqual(
            result["e2e_ms"],
            250.0,
            places=3,
        )

    def test_rejects_non_positive_timeout(
        self,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "request_timeout must be positive",
        ):
            client.send_stream_request(
                base_url=(
                    "http://127.0.0.1:8000"
                ),
                model="Qwen-Test",
                prompt="prompt",
                max_tokens=64,
                request_timeout=0,
                request_index=0,
            )


if __name__ == "__main__":
    unittest.main()
