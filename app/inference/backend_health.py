from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import requests

from app.inference.backend import InferenceBackend
from app.inference.registry import (
    InferenceBackendRegistry,
    inference_backend_registry,
)
from app.inference.vllm_backend import VLLMBackend


@dataclass(frozen=True)
class BackendHealth:
    name: str
    configured: bool
    healthy: bool
    status: str
    detail: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BackendHealthService:
    def __init__(
        self,
        registry: InferenceBackendRegistry = (
            inference_backend_registry
        ),
        health_timeout_seconds: float = 2.0,
    ) -> None:
        if health_timeout_seconds <= 0:
            raise ValueError(
                "backend health timeout "
                "must be positive"
            )

        self.registry = registry
        self.health_timeout_seconds = (
            health_timeout_seconds
        )

    def check_backend(
        self,
        backend: InferenceBackend,
    ) -> BackendHealth:
        if isinstance(
            backend,
            VLLMBackend,
        ):
            return self._check_vllm(
                backend
            )

        return BackendHealth(
            name=backend.name,
            configured=True,
            healthy=True,
            status="healthy",
            detail=(
                "in-process backend "
                "is registered"
            ),
            metadata={
                "kind": "in-process",
            },
        )

    def _check_vllm(
        self,
        backend: VLLMBackend,
    ) -> BackendHealth:
        metadata = {
            "kind": "remote-http",
            "base_url": backend.base_url,
            "model": backend.model,
        }

        if not backend.configured:
            return BackendHealth(
                name=backend.name,
                configured=False,
                healthy=False,
                status="unconfigured",
                detail=(
                    "VLLM_MODEL is not "
                    "configured"
                ),
                metadata=metadata,
            )

        health_url = (
            f"{backend.base_url}/health"
        )

        try:
            response = requests.get(
                health_url,
                headers=(
                    backend.build_headers()
                ),
                timeout=(
                    self.health_timeout_seconds
                ),
            )

            response.raise_for_status()

        except requests.RequestException as error:
            return BackendHealth(
                name=backend.name,
                configured=True,
                healthy=False,
                status="unavailable",
                detail=(
                    "vLLM health check "
                    f"failed: {error}"
                ),
                metadata=metadata,
            )

        return BackendHealth(
            name=backend.name,
            configured=True,
            healthy=True,
            status="healthy",
            detail=(
                "vLLM health endpoint "
                "is reachable"
            ),
            metadata=metadata,
        )

    def get_backend_health(
        self,
        selector: str,
    ) -> BackendHealth:
        backend = self.registry.resolve(
            selector
        )

        return self.check_backend(
            backend
        )

    def snapshot(
        self,
    ) -> dict[str, Any]:
        backend_names = (
            self.registry
            .available_backends()
        )

        health_items = [
            self.check_backend(
                self.registry.resolve(
                    backend_name
                )
            )
            for backend_name
            in backend_names
        ]

        healthy_count = sum(
            item.healthy
            for item in health_items
        )

        configured_count = sum(
            item.configured
            for item in health_items
        )

        return {
            "registered_count": len(
                health_items
            ),
            "configured_count": (
                configured_count
            ),
            "healthy_count": (
                healthy_count
            ),
            "all_healthy": (
                healthy_count
                == len(health_items)
            ),
            "backends": [
                item.to_dict()
                for item in health_items
            ],
            "selectors": list(
                self.registry
                .available_selectors()
            ),
        }


backend_health_service = (
    BackendHealthService()
)