from collections.abc import Iterable

from app.inference.backend import InferenceBackend
from app.inference.mock_backend import mock_backend
from app.inference.transformers_backend import (
    transformers_backend,
)
from app.inference.vllm_backend import vllm_backend


class InferenceBackendRegistry:
    def __init__(self) -> None:
        self._backends: dict[
            str,
            InferenceBackend,
        ] = {}

    @staticmethod
    def normalize_selector(
        selector: str,
    ) -> str:
        if not isinstance(selector, str):
            raise TypeError(
                "inference backend selector "
                "must be a string"
            )

        normalized = selector.strip().lower()

        if not normalized:
            raise ValueError(
                "inference backend selector "
                "cannot be empty"
            )

        return normalized

    def register(
        self,
        backend: InferenceBackend,
        aliases: Iterable[str] = (),
    ) -> InferenceBackend:
        if not isinstance(
            backend,
            InferenceBackend,
        ):
            raise TypeError(
                "backend must implement "
                "InferenceBackend"
            )

        selectors = {
            self.normalize_selector(
                backend.name
            ),
            *(
                self.normalize_selector(
                    alias
                )
                for alias in aliases
            ),
        }

        conflicts = sorted(
            selector
            for selector in selectors
            if (
                selector in self._backends
                and self._backends[
                    selector
                ]
                is not backend
            )
        )

        if conflicts:
            joined = ", ".join(conflicts)

            raise ValueError(
                "inference backend selector "
                "already registered: "
                f"{joined}"
            )

        for selector in selectors:
            self._backends[
                selector
            ] = backend

        return backend

    def resolve(
        self,
        selector: str,
    ) -> InferenceBackend:
        normalized = (
            self.normalize_selector(
                selector
            )
        )

        try:
            return self._backends[
                normalized
            ]

        except KeyError as error:
            available = ", ".join(
                self.available_selectors()
            )

            raise ValueError(
                "unknown inference backend "
                f"selector '{selector}'. "
                "Available selectors: "
                f"{available}"
            ) from error

    def available_selectors(
        self,
    ) -> tuple[str, ...]:
        return tuple(
            sorted(self._backends)
        )

    def available_backends(
        self,
    ) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    backend.name
                    for backend
                    in self._backends.values()
                }
            )
        )


inference_backend_registry = (
    InferenceBackendRegistry()
)

inference_backend_registry.register(
    transformers_backend,
    aliases=(
        "local-llm",
        "transformers",
    ),
)

inference_backend_registry.register(
    mock_backend,
    aliases=(
        "mock-llm",
        "mock",
    ),
)

inference_backend_registry.register(
    vllm_backend,
    aliases=(
        "vllm",
        "vllm-llm",
    ),
)