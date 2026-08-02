from fastapi.testclient import TestClient

from app.api import queue as queue_api
from app.kvcache.policy import KVCachePolicyContext
from app.kvcache.registry import (
    kv_cache_policy_registry,
)
from app.main import app


client = TestClient(app)


def test_full_policy_preserves_cache():
    cache = object()

    context = KVCachePolicyContext(
        request_id="full-policy-test",
        stage="prefill",
        decode_step=0,
        prompt_tokens=12,
        generated_tokens=0,
        cached_tokens=12,
        model_name="test-model",
        device="cpu",
    )

    policy = kv_cache_policy_registry.create(
        "full"
    )

    result = policy.apply(cache, context)

    assert result.past_key_values is cache
    assert result.policy_name == "full"
    assert result.tokens_before == 12
    assert result.tokens_after == 12
    assert result.evicted_tokens == 0
    assert result.metadata["cache_modified"] is False
    assert result.metadata["retention"] == "all"


def test_registry_contains_full_policy():
    assert "full" in (
        kv_cache_policy_registry.available()
    )


def test_sync_api_accepts_full_policy():
    response = client.post(
        "/chat",
        json={
            "prompt": "full policy API test",
            "model": "mock-llm",
            "max_tokens": 4,
            "kv_policy": "full",
            "kv_policy_config": {},
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["kv_policy"] == "full"
    assert data["kv_policy_evicted_tokens"] == 0


def test_async_api_accepts_full_policy():
    captured = {}

    original_enqueue = queue_api.redis_queue.enqueue
    original_queue_size = queue_api.redis_queue.queue_size

    def fake_enqueue(**kwargs):
        captured.update(kwargs)
        return "full-policy-job"

    try:
        queue_api.redis_queue.enqueue = fake_enqueue
        queue_api.redis_queue.queue_size = lambda: 1

        response = client.post(
            "/queue/chat",
            json={
                "prompt": "full policy queue test",
                "model": "mock-llm",
                "max_tokens": 4,
                "kv_policy": "full",
                "kv_policy_config": {},
            },
        )
    finally:
        queue_api.redis_queue.enqueue = original_enqueue
        queue_api.redis_queue.queue_size = original_queue_size

    assert response.status_code == 200

    data = response.json()

    assert data["job_id"] == "full-policy-job"
    assert data["kv_policy"] == "full"
    assert captured["kv_policy"] == "full"
    assert captured["kv_policy_config"] == {}


def main():
    test_full_policy_preserves_cache()
    test_registry_contains_full_policy()
    test_sync_api_accepts_full_policy()
    test_async_api_accepts_full_policy()

    print(
        "[PASS] Full KV Cache Policy tests completed"
    )


if __name__ == "__main__":
    main()
