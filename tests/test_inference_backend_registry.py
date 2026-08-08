import unittest

from app.inference.backend import (
    GenerationRequest,
    InferenceBackend,
)
from app.inference.registry import (
    InferenceBackendRegistry,
    inference_backend_registry,
)
from app.inference.result import GenerationResult


class StubBackend(InferenceBackend):
    name = "stub"

    def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        raise NotImplementedError


class AlternateBackend(InferenceBackend):
    name = "alternate"

    def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        raise NotImplementedError


class ProductionRegistryTests(unittest.TestCase):
    def test_resolves_transformers_model_alias(self):
        backend = inference_backend_registry.resolve(
            "local-llm"
        )

        self.assertEqual(
            backend.name,
            "transformers",
        )

    def test_resolves_transformers_backend_name(self):
        backend = inference_backend_registry.resolve(
            "transformers"
        )

        self.assertEqual(
            backend.name,
            "transformers",
        )

    def test_resolves_mock_model_alias(self):
        backend = inference_backend_registry.resolve(
            "mock-llm"
        )

        self.assertEqual(
            backend.name,
            "mock",
        )

    def test_lists_registered_backends(self):
        self.assertEqual(
            inference_backend_registry.available_backends(),
            (
                "mock",
                "transformers",
            ),
        )


class RegistryContractTests(unittest.TestCase):
    def setUp(self):
        self.registry = InferenceBackendRegistry()
        self.backend = StubBackend()

    def test_registers_backend_name_and_aliases(self):
        self.registry.register(
            self.backend,
            aliases=(
                "stub-llm",
                "test-model",
            ),
        )

        self.assertIs(
            self.registry.resolve("stub"),
            self.backend,
        )
        self.assertIs(
            self.registry.resolve("stub-llm"),
            self.backend,
        )
        self.assertIs(
            self.registry.resolve("test-model"),
            self.backend,
        )

    def test_normalizes_selector_case_and_whitespace(self):
        self.registry.register(
            self.backend,
            aliases=("stub-llm",),
        )

        self.assertIs(
            self.registry.resolve("  STUB-LLM  "),
            self.backend,
        )

    def test_rejects_empty_selector(self):
        with self.assertRaisesRegex(
            ValueError,
            "cannot be empty",
        ):
            self.registry.resolve("   ")

    def test_rejects_unknown_selector(self):
        self.registry.register(
            self.backend,
            aliases=("stub-llm",),
        )

        with self.assertRaisesRegex(
            ValueError,
            "unknown inference backend selector",
        ) as context:
            self.registry.resolve("vllm")

        self.assertIn(
            "stub-llm",
            str(context.exception),
        )

    def test_rejects_conflicting_alias(self):
        self.registry.register(
            self.backend,
            aliases=("shared-model",),
        )

        with self.assertRaisesRegex(
            ValueError,
            "already registered",
        ):
            self.registry.register(
                AlternateBackend(),
                aliases=("shared-model",),
            )

    def test_allows_idempotent_registration(self):
        self.registry.register(
            self.backend,
            aliases=("stub-llm",),
        )

        registered = self.registry.register(
            self.backend,
            aliases=("stub-llm",),
        )

        self.assertIs(
            registered,
            self.backend,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)