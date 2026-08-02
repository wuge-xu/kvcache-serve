from fastapi.testclient import TestClient

from app.api import queue as queue_api
from app.main import app


client = TestClient(app)


def test_sync_api_accepts_sliding_window():
    response = client.post(
        "/chat",
        json={
            "prompt": "sliding window API test",
            "model": "mock-llm",
            "max_tokens": 4,
            "kv_policy": "sliding_window",
            "kv_policy_config": {
                "window_size": 8,
            },
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["kv_policy"] == "sliding_window"


def test_async_api_accepts_sliding_window():
    captured = {}

    original_enqueue = (
        queue_api.redis_queue.enqueue
    )
    original_queue_size = (
        queue_api.redis_queue.queue_size
    )

    def fake_enqueue(**kwargs):
        captured.update(kwargs)
        return "sliding-window-api-job"

    try:
        queue_api.redis_queue.enqueue = (
            fake_enqueue
        )

        queue_api.redis_queue.queue_size = (
            lambda: 1
        )

        response = client.post(
            "/queue/chat",
            json={
                "prompt": "queue sliding window test",
                "model": "mock-llm",
                "max_tokens": 4,
                "kv_policy": "sliding_window",
                "kv_policy_config": {
                    "window_size": 8,
                },
            },
        )
    finally:
        queue_api.redis_queue.enqueue = (
            original_enqueue
        )

        queue_api.redis_queue.queue_size = (
            original_queue_size
        )

    assert response.status_code == 200

    data = response.json()

    assert (
        data["job_id"]
        == "sliding-window-api-job"
    )

    assert (
        data["kv_policy"]
        == "sliding_window"
    )

    assert data["kv_policy_config"] == {
        "window_size": 8,
    }

    assert captured["kv_policy"] == (
        "sliding_window"
    )

    assert captured["kv_policy_config"] == {
        "window_size": 8,
    }


def test_sync_api_rejects_invalid_window():
    response = client.post(
        "/chat",
        json={
            "prompt": "invalid sliding window",
            "model": "mock-llm",
            "kv_policy": "sliding_window",
            "kv_policy_config": {
                "window_size": 0,
            },
        },
    )

    assert response.status_code == 400

    assert (
        "positive integer window_size"
        in response.json()["detail"]
    )


def test_async_api_rejects_missing_window():
    response = client.post(
        "/queue/chat",
        json={
            "prompt": "missing sliding window",
            "model": "mock-llm",
            "kv_policy": "sliding_window",
            "kv_policy_config": {},
        },
    )

    assert response.status_code == 400

    assert (
        "positive integer window_size"
        in response.json()["detail"]
    )


def main():
    test_sync_api_accepts_sliding_window()
    test_async_api_accepts_sliding_window()
    test_sync_api_rejects_invalid_window()
    test_async_api_rejects_missing_window()

    print(
        "[PASS] Sliding Window API "
        "tests completed"
    )


if __name__ == "__main__":
    main()
