import time
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from app.api.chat import ChatRequest, chat
from app.inference.backend import (
    GenerationRequest,
    InferenceBackend,
)
from app.inference.result import GenerationResult
from app.scheduler.redis_queue import QueueTask
from app.worker import (
    controlled_failure_backend,
    process_task,
    resolve_backend,
)


class StubBackend(InferenceBackend):
    name = "stub"

    def __init__(self) -> None:
        self.last_request: GenerationRequest | None = None

    def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        self.last_request = request

        return GenerationResult(
            request_id=request.request_id,
            answer="stub answer",
            model="stub-model",
            backend=self.name,
            device="test",
            prompt_tokens=4,
            completion_tokens=2,
            total_tokens=6,
            latency_ms=1.5,
            prefill_ms=0.5,
            decode_ms=1.0,
            ttft_ms=0.5,
            avg_itl_ms=0.5,
            tokens_per_second=1333.33,
            kv_cache_tokens=6,
            kv_cache_memory_bytes=192,
            kv_cache_memory_mb=0.0002,
            kv_policy=request.kv_policy,
            kv_policy_applied_count=1,
            kv_policy_tokens_before=6,
            kv_policy_tokens_after=6,
            kv_policy_evicted_tokens=0,
        )


class RecordingQueue:
    def __init__(self) -> None:
        self.processing: list[QueueTask] = []
        self.results: list[tuple[QueueTask, dict]] = []
        self.requeued: list[tuple[QueueTask, str]] = []
        self.errors: list[tuple[QueueTask, str]] = []
        self.inference_durations: list[float] = []

    def set_processing(
        self,
        task: QueueTask,
    ) -> None:
        self.processing.append(task)

    def set_result(
        self,
        task: QueueTask,
        result: dict,
    ) -> None:
        self.results.append((task, result))

    def requeue(
        self,
        task: QueueTask,
        error: str,
    ) -> None:
        self.requeued.append((task, error))

    def set_error(
        self,
        task: QueueTask,
        error: str,
    ) -> None:
        self.errors.append((task, error))

    def record_inference_duration(
        self,
        duration_seconds: float,
    ) -> None:
        self.inference_durations.append(
            duration_seconds
        )


def build_task(
    model: str,
    attempts: int = 0,
    max_retries: int = 1,
) -> QueueTask:
    return QueueTask(
        job_id="routing-test-job",
        prompt="test prompt",
        system_prompt=None,
        model=model,
        max_tokens=8,
        created_at=time.time(),
        attempts=attempts,
        max_retries=max_retries,
        kv_policy="noop",
        kv_policy_config={},
    )


class ChatBackendRoutingTests(
    unittest.IsolatedAsyncioTestCase
):
    async def test_chat_resolves_backend_through_registry(
        self,
    ):
        backend = StubBackend()

        request = ChatRequest(
            prompt="hello",
            model="future-vllm",
            max_tokens=2,
            kv_policy="noop",
        )

        with patch(
            "app.api.chat."
            "inference_backend_registry.resolve",
            return_value=backend,
        ) as resolver:
            response = await chat(request)

        resolver.assert_called_once_with(
            "future-vllm"
        )

        self.assertEqual(
            response.backend,
            "stub",
        )
        self.assertEqual(
            response.answer,
            "stub answer",
        )
        self.assertIsNotNone(
            backend.last_request
        )
        self.assertEqual(
            backend.last_request.kv_policy,
            "noop",
        )

    async def test_chat_rejects_unknown_backend(
        self,
    ):
        request = ChatRequest(
            prompt="hello",
            model="missing-backend",
        )

        with patch(
            "app.api.chat."
            "inference_backend_registry.resolve",
            side_effect=ValueError(
                "unknown inference backend selector "
                "'missing-backend'"
            ),
        ):
            with self.assertRaises(
                HTTPException
            ) as context:
                await chat(request)

        self.assertEqual(
            context.exception.status_code,
            400,
        )
        self.assertIn(
            "unknown inference backend selector",
            context.exception.detail,
        )


class WorkerBackendRoutingTests(
    unittest.TestCase
):
    def test_worker_resolves_production_aliases(
        self,
    ):
        self.assertEqual(
            resolve_backend(
                "local-llm"
            ).name,
            "transformers",
        )
        self.assertEqual(
            resolve_backend(
                "mock-llm"
            ).name,
            "mock",
        )

    def test_worker_preserves_failure_backend(
        self,
    ):
        self.assertIs(
            resolve_backend("fail-test"),
            controlled_failure_backend,
        )

    def test_worker_rejects_unknown_backend(
        self,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "unknown inference backend selector",
        ):
            resolve_backend(
                "missing-backend"
            )

    def test_unknown_backend_is_requeued(
        self,
    ):
        queue = RecordingQueue()
        task = build_task(
            model="missing-backend",
            attempts=0,
            max_retries=1,
        )

        outcome = process_task(
            task,
            queue=queue,
        )

        self.assertEqual(
            outcome,
            "queued",
        )
        self.assertEqual(
            len(queue.requeued),
            1,
        )
        self.assertEqual(
            queue.errors,
            [],
        )
        self.assertIn(
            "unknown inference backend selector",
            queue.requeued[0][1],
        )
        self.assertEqual(
            len(queue.inference_durations),
            1,
        )

    def test_unknown_backend_exhaustion_fails(
        self,
    ):
        queue = RecordingQueue()
        task = build_task(
            model="missing-backend",
            attempts=1,
            max_retries=1,
        )

        outcome = process_task(
            task,
            queue=queue,
        )

        self.assertEqual(
            outcome,
            "failed",
        )
        self.assertEqual(
            queue.requeued,
            [],
        )
        self.assertEqual(
            len(queue.errors),
            1,
        )
        self.assertIn(
            "unknown inference backend selector",
            queue.errors[0][1],
        )
        self.assertEqual(
            len(queue.inference_durations),
            1,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)