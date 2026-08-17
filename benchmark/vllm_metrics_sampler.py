from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

import requests


DEFAULT_SAMPLE_INTERVAL_SECONDS = 0.1
DEFAULT_REQUEST_TIMEOUT_SECONDS = 2.0


@dataclass(frozen=True)
class VLLMMetricsSample:
    timestamp_unix: float
    elapsed_seconds: float

    kv_cache_usage_perc: float | None

    num_requests_running: float | None
    num_requests_waiting: float | None

    waiting_capacity: float | None
    waiting_deferred: float | None

    num_preemptions_total: float | None

    prefix_cache_queries_total: float | None
    prefix_cache_hits_total: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _metric_matches(
    line: str,
    metric_name: str,
) -> bool:
    if not line.startswith(metric_name):
        return False

    suffix = line[len(metric_name):]

    if not suffix:
        return True

    return suffix[0] in {
        "{",
        " ",
        "\t",
    }


def _labels_match(
    line: str,
    required_labels: dict[str, str],
) -> bool:
    if not required_labels:
        return True

    left_brace = line.find("{")
    right_brace = line.find("}")

    if (
        left_brace < 0
        or right_brace < 0
        or right_brace <= left_brace
    ):
        return False

    labels_text = line[
        left_brace + 1:right_brace
    ]

    for key, value in required_labels.items():
        expected = f'{key}="{value}"'

        if expected not in labels_text:
            return False

    return True


def _extract_metric_values(
    text: str,
    metric_name: str,
    *,
    required_labels: dict[str, str] | None = None,
) -> list[float]:
    labels = (
        required_labels
        if required_labels is not None
        else {}
    )

    values: list[float] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()

        if not line:
            continue

        if line.startswith("#"):
            continue

        if not _metric_matches(
            line,
            metric_name,
        ):
            continue

        if not _labels_match(
            line,
            labels,
        ):
            continue

        parts = line.rsplit(
            None,
            1,
        )

        if len(parts) != 2:
            continue

        try:
            values.append(
                float(parts[1])
            )
        except ValueError:
            continue

    return values


def _sum_metric(
    text: str,
    metric_name: str,
    *,
    required_labels: dict[str, str] | None = None,
) -> float | None:
    values = _extract_metric_values(
        text,
        metric_name,
        required_labels=required_labels,
    )

    if not values:
        return None

    return sum(values)


def _max_metric(
    text: str,
    metric_name: str,
    *,
    required_labels: dict[str, str] | None = None,
) -> float | None:
    values = _extract_metric_values(
        text,
        metric_name,
        required_labels=required_labels,
    )

    if not values:
        return None

    return max(values)


def parse_vllm_metrics(
    text: str,
    *,
    timestamp_unix: float,
    elapsed_seconds: float,
) -> VLLMMetricsSample:
    return VLLMMetricsSample(
        timestamp_unix=timestamp_unix,
        elapsed_seconds=elapsed_seconds,

        kv_cache_usage_perc=_max_metric(
            text,
            "vllm:kv_cache_usage_perc",
        ),

        num_requests_running=_sum_metric(
            text,
            "vllm:num_requests_running",
        ),

        num_requests_waiting=_sum_metric(
            text,
            "vllm:num_requests_waiting",
        ),

        waiting_capacity=_sum_metric(
            text,
            "vllm:num_requests_waiting_by_reason",
            required_labels={
                "reason": "capacity",
            },
        ),

        waiting_deferred=_sum_metric(
            text,
            "vllm:num_requests_waiting_by_reason",
            required_labels={
                "reason": "deferred",
            },
        ),

        num_preemptions_total=_sum_metric(
            text,
            "vllm:num_preemptions_total",
        ),

        prefix_cache_queries_total=_sum_metric(
            text,
            "vllm:prefix_cache_queries_total",
        ),

        prefix_cache_hits_total=_sum_metric(
            text,
            "vllm:prefix_cache_hits_total",
        ),
    )


def fetch_vllm_metrics(
    *,
    base_url: str,
    request_timeout: float = (
        DEFAULT_REQUEST_TIMEOUT_SECONDS
    ),
    elapsed_seconds: float = 0.0,
) -> VLLMMetricsSample:
    if request_timeout <= 0:
        raise ValueError(
            "request_timeout must be positive"
        )

    url = (
        f"{base_url.rstrip('/')}"
        "/metrics"
    )

    response = requests.get(
        url,
        timeout=request_timeout,
    )

    response.raise_for_status()

    return parse_vllm_metrics(
        response.text,
        timestamp_unix=time.time(),
        elapsed_seconds=elapsed_seconds,
    )


def _non_none_values(
    samples: list[VLLMMetricsSample],
    field: str,
) -> list[float]:
    values: list[float] = []

    for sample in samples:
        value = getattr(
            sample,
            field,
        )

        if value is not None:
            values.append(
                float(value)
            )

    return values


def _peak(
    samples: list[VLLMMetricsSample],
    field: str,
) -> float | None:
    values = _non_none_values(
        samples,
        field,
    )

    if not values:
        return None

    return max(values)


def _first_last(
    samples: list[VLLMMetricsSample],
    field: str,
) -> tuple[
    float | None,
    float | None,
]:
    values = _non_none_values(
        samples,
        field,
    )

    if not values:
        return None, None

    return values[0], values[-1]


def _counter_summary(
    samples: list[VLLMMetricsSample],
    field: str,
) -> dict[str, float | None]:
    start, end = _first_last(
        samples,
        field,
    )

    delta: float | None = None

    if (
        start is not None
        and end is not None
    ):
        delta = end - start

    return {
        "start": start,
        "end": end,
        "delta": delta,
    }


def summarize_metric_samples(
    samples: list[VLLMMetricsSample],
) -> dict[str, Any]:
    if not samples:
        return {
            "sample_count": 0,
            "duration_seconds": None,
            "peak_kv_cache_usage_perc": None,
            "peak_kv_cache_usage_percent": None,
            "peak_num_requests_running": None,
            "peak_num_requests_waiting": None,
            "peak_waiting_capacity": None,
            "peak_waiting_deferred": None,
            "preemptions": {
                "start": None,
                "end": None,
                "delta": None,
            },
            "prefix_cache_queries": {
                "start": None,
                "end": None,
                "delta": None,
            },
            "prefix_cache_hits": {
                "start": None,
                "end": None,
                "delta": None,
            },
            "prefix_cache_hit_rate_delta": None,
        }

    peak_kv = _peak(
        samples,
        "kv_cache_usage_perc",
    )

    preemptions = _counter_summary(
        samples,
        "num_preemptions_total",
    )

    prefix_queries = _counter_summary(
        samples,
        "prefix_cache_queries_total",
    )

    prefix_hits = _counter_summary(
        samples,
        "prefix_cache_hits_total",
    )

    hit_rate_delta: float | None = None

    query_delta = prefix_queries[
        "delta"
    ]

    hit_delta = prefix_hits[
        "delta"
    ]

    if (
        query_delta is not None
        and query_delta > 0
        and hit_delta is not None
    ):
        hit_rate_delta = (
            hit_delta / query_delta
        )

    duration_seconds = (
        samples[-1].elapsed_seconds
        - samples[0].elapsed_seconds
    )

    return {
        "sample_count": len(samples),
        "duration_seconds": round(
            duration_seconds,
            6,
        ),
        "peak_kv_cache_usage_perc": (
            peak_kv
        ),
        "peak_kv_cache_usage_percent": (
            round(
                peak_kv * 100.0,
                4,
            )
            if peak_kv is not None
            else None
        ),
        "peak_num_requests_running": _peak(
            samples,
            "num_requests_running",
        ),
        "peak_num_requests_waiting": _peak(
            samples,
            "num_requests_waiting",
        ),
        "peak_waiting_capacity": _peak(
            samples,
            "waiting_capacity",
        ),
        "peak_waiting_deferred": _peak(
            samples,
            "waiting_deferred",
        ),
        "preemptions": preemptions,
        "prefix_cache_queries": (
            prefix_queries
        ),
        "prefix_cache_hits": prefix_hits,
        "prefix_cache_hit_rate_delta": (
            round(
                hit_rate_delta,
                6,
            )
            if hit_rate_delta is not None
            else None
        ),
    }


class VLLMMetricsSampler:
    def __init__(
        self,
        *,
        base_url: str,
        interval_seconds: float = (
            DEFAULT_SAMPLE_INTERVAL_SECONDS
        ),
        request_timeout: float = (
            DEFAULT_REQUEST_TIMEOUT_SECONDS
        ),
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError(
                "interval_seconds must be positive"
            )

        if request_timeout <= 0:
            raise ValueError(
                "request_timeout must be positive"
            )

        self.base_url = base_url
        self.interval_seconds = (
            interval_seconds
        )
        self.request_timeout = (
            request_timeout
        )

        self._samples: list[
            VLLMMetricsSample
        ] = []

        self._errors: list[
            dict[str, Any]
        ] = []

        self._lock = threading.Lock()
        self._stop_event = threading.Event()

        self._thread: (
            threading.Thread | None
        ) = None

        self._started_at_perf: (
            float | None
        ) = None

    @property
    def samples(
        self,
    ) -> list[VLLMMetricsSample]:
        with self._lock:
            return list(
                self._samples
            )

    @property
    def errors(
        self,
    ) -> list[dict[str, Any]]:
        with self._lock:
            return list(
                self._errors
            )

    @property
    def running(
        self,
    ) -> bool:
        return (
            self._thread is not None
            and self._thread.is_alive()
        )

    def start(self) -> None:
        if self.running:
            raise RuntimeError(
                "metrics sampler is already running"
            )

        with self._lock:
            self._samples.clear()
            self._errors.clear()

        self._stop_event.clear()

        self._started_at_perf = (
            time.perf_counter()
        )

        self._thread = threading.Thread(
            target=self._run,
            name="vllm-metrics-sampler",
            daemon=True,
        )

        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return

        self._stop_event.set()

        self._thread.join(
            timeout=max(
                1.0,
                self.request_timeout + 1.0,
            )
        )

        self._thread = None

    def sample_once(
        self,
    ) -> VLLMMetricsSample:
        started_at = (
            self._started_at_perf
            if self._started_at_perf
            is not None
            else time.perf_counter()
        )

        elapsed_seconds = (
            time.perf_counter()
            - started_at
        )

        sample = fetch_vllm_metrics(
            base_url=self.base_url,
            request_timeout=(
                self.request_timeout
            ),
            elapsed_seconds=(
                elapsed_seconds
            ),
        )

        with self._lock:
            self._samples.append(
                sample
            )

        return sample

    def summary(
        self,
    ) -> dict[str, Any]:
        return summarize_metric_samples(
            self.samples
        )

    def _record_error(
        self,
        error: Exception,
    ) -> None:
        started_at = (
            self._started_at_perf
            if self._started_at_perf
            is not None
            else time.perf_counter()
        )

        elapsed_seconds = (
            time.perf_counter()
            - started_at
        )

        record = {
            "timestamp_unix": (
                time.time()
            ),
            "elapsed_seconds": (
                round(
                    elapsed_seconds,
                    6,
                )
            ),
            "error": str(error),
        }

        with self._lock:
            self._errors.append(
                record
            )

    def _run(self) -> None:
        while not self._stop_event.is_set():
            cycle_started = (
                time.perf_counter()
            )

            try:
                self.sample_once()
            except Exception as error:
                self._record_error(
                    error
                )

            cycle_elapsed = (
                time.perf_counter()
                - cycle_started
            )

            sleep_seconds = max(
                0.0,
                self.interval_seconds
                - cycle_elapsed,
            )

            self._stop_event.wait(
                sleep_seconds
            )

    def __enter__(
        self,
    ) -> VLLMMetricsSampler:
        self.start()
        return self

    def __exit__(
        self,
        exc_type,
        exc,
        traceback,
    ) -> bool:
        self.stop()
        return False
