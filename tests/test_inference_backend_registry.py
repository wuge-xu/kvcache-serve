import unittest

from app.inference.backend import (
    GenerationRequest,
    InferenceBackend,
)
from app.inference.registry import (
    InferenceBackendRegistry,
    inference_backend_registry,
)


class StubBackend(InferenceBackend):
    def __init__(
        self,
        name: str,
    ) -> None:
        self.name = name

    def generate(
        self,
        request: GenerationRequest,
    ):
        raise NotImplementedError


class ProductionRegistryTests(
    unittest.TestCase
):
    def test_resolves_transformers_model_alias(
        self,
    ):
        backend = (
            inference_backend_registry.resolve(
                "local-llm"
            )
        )

        self.assertEqual(
            backend.name,
            "transformers",
        )

    def test_resolves_transformers_backend_name(
        self,
    ):
        backend = (
            inference_backend_registry.resolve(
                "transformers"
            )
        )

        self.assertEqual(
            backend.name,
            "transformers",
        )

    def test_resolves_mock_model_alias(
        self,
    ):
        backend = (
            inference_backend_registry.resolve(
                "mock-llm"
            )
        )

        self.assertEqual(
            backend.name,
            "mock",
        )

    def test_resolves_vllm_backend_name(
        self,
    ):
        backend = (
            inference_backend_registry.resolve(
                "vllm"
            )
        )

        self.assertEqual(
            backend.name,
            "vllm",
        )

    def test_resolves_vllm_model_alias(
        self,
    ):
        backend = (
            inference_backend_registry.resolve(
                "  VLLM-LLM  "
            )
        )

        self.assertEqual(
            backend.name,
            "vllm",
        )

    def test_lists_registered_backends(
        self,
    ):
        self.assertEqual(
            inference_backend_registry
            .available_backends(),
            (
                "mock",
                "transformers",
                "vllm",
            ),
        )


class RegistryContractTests(
    unittest.TestCase
):
    def test_registers_backend_name_and_aliases(
        self,
    ):
        registry = (
            InferenceBackendRegistry()
        )

        backend = StubBackend(
            "custom"
        )

        registry.register(
            backend,
            aliases=(
                "custom-model",
                "custom-alias",
            ),
        )

        self.assertIs(
            registry.resolve(
                "custom"
            ),
            backend,
        )

        self.assertIs(
            registry.resolve(
                "custom-model"
            ),
            backend,
        )

        self.assertIs(
            registry.resolve(
                "custom-alias"
            ),
            backend,
        )

    def test_normalizes_selector_case_and_whitespace(
        self,
    ):
        registry = (
            InferenceBackendRegistry()
        )

        backend = StubBackend(
            "custom"
        )

        registry.register(
            backend,
            aliases=(
                "custom-model",
            ),
        )

        self.assertIs(
            registry.resolve(
                "  CUSTOM-MODEL  "
            ),
            backend,
        )

    def test_rejects_empty_selector(
        self,
    ):
        registry = (
            InferenceBackendRegistry()
        )

        with self.assertRaisesRegex(
            ValueError,
            "cannot be empty",
        ):
            registry.resolve("   ")

    def test_rejects_unknown_selector(
        self,
    ):
        registry = (
            InferenceBackendRegistry()
        )

        backend = StubBackend(
            "custom"
        )

        registry.register(
            backend
        )

        with self.assertRaisesRegex(
            ValueError,
            "unknown inference backend",
        ):
            registry.resolve(
                "missing"
            )

    def test_rejects_conflicting_alias(
        self,
    ):
        registry = (
            InferenceBackendRegistry()
        )

        first_backend = StubBackend(
            "first"
        )

        second_backend = StubBackend(
            "second"
        )

        registry.register(
            first_backend,
            aliases=(
                "shared",
            ),
        )

        with self.assertRaisesRegex(
            ValueError,
            "already registered",
        ):
            registry.register(
                second_backend,
                aliases=(
                    "shared",
                ),
            )

    def test_allows_idempotent_registration(
        self,
    ):
        registry = (
            InferenceBackendRegistry()
        )

        backend = StubBackend(
            "custom"
        )

        registry.register(
            backend,
            aliases=(
                "custom-model",
            ),
        )

        registry.register(
            backend,
            aliases=(
                "custom-model",
            ),
        )

        self.assertIs(
            registry.resolve(
                "custom-model"
            ),
            backend,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)