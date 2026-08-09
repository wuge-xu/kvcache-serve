import unittest
from unittest.mock import Mock, patch

import requests

from app.inference.backend_health import (
    BackendHealthService,
)
from app.inference.registry import (
    InferenceBackendRegistry,
)
from app.inference.vllm_backend import (
    VLLMBackend,
)
from app.inference.mock_backend import (
    MockBackend,
)


class BackendHealthServiceTests(
    unittest.TestCase
):
    def test_local_backend_is_healthy(
        self,
    ):
        registry = (
            InferenceBackendRegistry()
        )

        backend = MockBackend()

        registry.register(
            backend,
            aliases=("mock-llm",),
        )

        service = BackendHealthService(
            registry=registry
        )

        health = (
            service.get_backend_health(
                "mock-llm"
            )
        )

        self.assertTrue(
            health.configured
        )
        self.assertTrue(
            health.healthy
        )
        self.assertEqual(
            health.status,
            "healthy",
        )
        self.assertEqual(
            health.metadata["kind"],
            "in-process",
        )

    def test_unconfigured_vllm(
        self,
    ):
        registry = (
            InferenceBackendRegistry()
        )

        backend = VLLMBackend(
            base_url=(
                "http://127.0.0.1:18080"
            ),
            model="",
        )

        registry.register(
            backend
        )

        service = BackendHealthService(
            registry=registry
        )

        health = (
            service.get_backend_health(
                "vllm"
            )
        )

        self.assertFalse(
            health.configured
        )
        self.assertFalse(
            health.healthy
        )
        self.assertEqual(
            health.status,
            "unconfigured",
        )

    @patch(
        "app.inference.backend_health."
        "requests.get"
    )
    def test_healthy_vllm(
        self,
        get,
    ):
        response = Mock()
        response.raise_for_status.return_value = (
            None
        )
        get.return_value = response

        registry = (
            InferenceBackendRegistry()
        )

        backend = VLLMBackend(
            base_url=(
                "http://vllm:8000"
            ),
            model="Qwen-Test",
        )

        registry.register(
            backend
        )

        service = BackendHealthService(
            registry=registry,
            health_timeout_seconds=1.5,
        )

        health = (
            service.get_backend_health(
                "vllm"
            )
        )

        self.assertTrue(
            health.configured
        )
        self.assertTrue(
            health.healthy
        )
        self.assertEqual(
            health.status,
            "healthy",
        )

        get.assert_called_once()

        self.assertEqual(
            get.call_args.args[0],
            "http://vllm:8000/health",
        )

        self.assertEqual(
            get.call_args.kwargs[
                "timeout"
            ],
            1.5,
        )

    @patch(
        "app.inference.backend_health."
        "requests.get"
    )
    def test_unavailable_vllm(
        self,
        get,
    ):
        get.side_effect = (
            requests.ConnectionError(
                "connection refused"
            )
        )

        registry = (
            InferenceBackendRegistry()
        )

        backend = VLLMBackend(
            base_url=(
                "http://vllm:8000"
            ),
            model="Qwen-Test",
        )

        registry.register(
            backend
        )

        service = BackendHealthService(
            registry=registry
        )

        health = (
            service.get_backend_health(
                "vllm"
            )
        )

        self.assertTrue(
            health.configured
        )
        self.assertFalse(
            health.healthy
        )
        self.assertEqual(
            health.status,
            "unavailable",
        )

    def test_snapshot_counts_backends(
        self,
    ):
        registry = (
            InferenceBackendRegistry()
        )

        registry.register(
            MockBackend()
        )

        registry.register(
            VLLMBackend(
                model="",
            )
        )

        service = BackendHealthService(
            registry=registry
        )

        snapshot = service.snapshot()

        self.assertEqual(
            snapshot[
                "registered_count"
            ],
            2,
        )
        self.assertEqual(
            snapshot[
                "configured_count"
            ],
            1,
        )
        self.assertEqual(
            snapshot[
                "healthy_count"
            ],
            1,
        )
        self.assertFalse(
            snapshot["all_healthy"]
        )

    def test_unknown_selector_raises(
        self,
    ):
        registry = (
            InferenceBackendRegistry()
        )

        registry.register(
            MockBackend()
        )

        service = BackendHealthService(
            registry=registry
        )

        with self.assertRaisesRegex(
            ValueError,
            "unknown inference backend",
        ):
            service.get_backend_health(
                "missing"
            )

    def test_rejects_invalid_timeout(
        self,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "timeout must be positive",
        ):
            BackendHealthService(
                health_timeout_seconds=0,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)