from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from app.worker import dequeue_task


class FakeConnectionPool:
    def __init__(self):
        self.disconnect_calls = 0

    def disconnect(self):
        self.disconnect_calls += 1


class FakeClient:
    def __init__(self):
        self.connection_pool = (
            FakeConnectionPool()
        )


class FailingQueue:
    def __init__(self, error):
        self.error = error
        self.client = FakeClient()
        self.dequeue_calls = 0

    def dequeue(
        self,
        timeout,
        worker_id,
    ):
        self.dequeue_calls += 1
        raise self.error


class SuccessfulQueue:
    def __init__(self):
        self.client = FakeClient()
        self.received_timeout = None
        self.received_worker_id = None

    def dequeue(
        self,
        timeout,
        worker_id,
    ):
        self.received_timeout = timeout
        self.received_worker_id = worker_id
        return {
            "job_id": "recovered-job",
        }


def test_timeout_does_not_terminate_worker():
    queue = FailingQueue(
        RedisTimeoutError(
            "simulated timeout"
        )
    )

    task = dequeue_task(
        queue=queue,
        worker_id="worker-timeout",
        timeout=5,
        retry_delay_seconds=0,
    )

    assert task is None
    assert queue.dequeue_calls == 1
    assert (
        queue.client
        .connection_pool
        .disconnect_calls
        == 1
    )


def test_connection_error_does_not_terminate_worker():
    queue = FailingQueue(
        RedisConnectionError(
            "simulated disconnect"
        )
    )

    task = dequeue_task(
        queue=queue,
        worker_id="worker-disconnect",
        timeout=5,
        retry_delay_seconds=0,
    )

    assert task is None
    assert queue.dequeue_calls == 1
    assert (
        queue.client
        .connection_pool
        .disconnect_calls
        == 1
    )


def test_successful_dequeue_is_unchanged():
    queue = SuccessfulQueue()

    task = dequeue_task(
        queue=queue,
        worker_id="worker-success",
        timeout=7,
        retry_delay_seconds=0,
    )

    assert task == {
        "job_id": "recovered-job",
    }

    assert queue.received_timeout == 7
    assert (
        queue.received_worker_id
        == "worker-success"
    )

    assert (
        queue.client
        .connection_pool
        .disconnect_calls
        == 0
    )


def main():
    test_timeout_does_not_terminate_worker()
    test_connection_error_does_not_terminate_worker()
    test_successful_dequeue_is_unchanged()

    print(
        "[PASS] Worker Redis recovery tests completed"
    )


if __name__ == "__main__":
    main()
