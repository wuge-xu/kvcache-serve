from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Request:
    request_id: str
    arrival_s: int
    base_work: float
    full_kv_gb: float


@dataclass
class ActiveRequest:
    request: Request
    admitted_s: int
    remaining_work: float


TOTAL_KV_CAPACITY_GB = 20.0

PROFILES = [
    0.0,
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
]

POLICIES = [
    "FULL",
    "FIXED_20",
    "FIXED_40",
    "FIXED_50",
    "THRESHOLD",
    "FRONTIER",
]

SLOWDOWN_COEFFICIENTS = [
    0.0,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1.0,
]

SEEDS = [
    20260822,
    20260823,
    20260824,
    20260825,
    20260826,
]


def build_low(seed: int) -> list[Request]:
    rng = random.Random(seed)
    requests = []
    now = 0

    for index in range(36):
        now += rng.randint(3, 5)

        requests.append(
            Request(
                request_id=f"L{index + 1}",
                arrival_s=now,
                base_work=float(
                    rng.randint(6, 10)
                ),
                full_kv_gb=round(
                    rng.uniform(2.0, 4.0),
                    2,
                ),
            )
        )

    return requests


def build_steady(seed: int) -> list[Request]:
    rng = random.Random(seed)
    requests = []
    now = 0

    for index in range(48):
        now += rng.randint(1, 2)

        requests.append(
            Request(
                request_id=f"S{index + 1}",
                arrival_s=now,
                base_work=float(
                    rng.randint(8, 12)
                ),
                full_kv_gb=round(
                    rng.uniform(3.0, 6.0),
                    2,
                ),
            )
        )

    return requests


def build_bursty(seed: int) -> list[Request]:
    rng = random.Random(seed)
    requests = []
    request_index = 1

    for burst_start in range(0, 70, 10):
        burst_size = rng.randint(4, 6)

        for _ in range(burst_size):
            requests.append(
                Request(
                    request_id=f"B{request_index}",
                    arrival_s=(
                        burst_start
                        + rng.randint(0, 1)
                    ),
                    base_work=float(
                        rng.randint(8, 14)
                    ),
                    full_kv_gb=round(
                        rng.uniform(2.5, 7.0),
                        2,
                    ),
                )
            )

            request_index += 1

    requests.sort(
        key=lambda request: (
            request.arrival_s,
            request.request_id,
        )
    )

    return requests


def build_mixed(seed: int) -> list[Request]:
    rng = random.Random(seed)
    requests = []
    now = 0

    for index in range(48):
        now += rng.randint(1, 2)

        is_large = rng.random() < 0.25

        if is_large:
            kv_gb = rng.uniform(7.0, 9.0)
            work = rng.randint(10, 16)
        else:
            kv_gb = rng.uniform(2.0, 4.5)
            work = rng.randint(6, 11)

        requests.append(
            Request(
                request_id=f"M{index + 1}",
                arrival_s=now,
                base_work=float(work),
                full_kv_gb=round(
                    kv_gb,
                    2,
                ),
            )
        )

    return requests


WORKLOAD_BUILDERS = {
    "LOW": build_low,
    "STEADY": build_steady,
    "BURSTY": build_bursty,
    "MIXED": build_mixed,
}


def active_full_kv(
    active: list[ActiveRequest],
) -> float:
    return sum(
        item.request.full_kv_gb
        for item in active
    )


def exact_ratio_for_total(
    total_full_kv_gb: float,
) -> float:
    if total_full_kv_gb <= TOTAL_KV_CAPACITY_GB:
        return 0.0

    return max(
        0.0,
        1.0
        - TOTAL_KV_CAPACITY_GB
        / total_full_kv_gb,
    )


def discrete_profile(
    required_ratio: float,
) -> float:
    for ratio in PROFILES:
        if ratio >= required_ratio:
            return ratio

    return PROFILES[-1]


def minimum_active_profile(
    active: list[ActiveRequest],
) -> float:
    required = exact_ratio_for_total(
        active_full_kv(active)
    )

    return discrete_profile(required)


def choose_profile(
    policy: str,
    active: list[ActiveRequest],
    waiting: list[Request],
) -> float:
    active_minimum = minimum_active_profile(
        active
    )

    if policy == "FULL":
        return 0.0

    if policy == "FIXED_20":
        return max(
            0.20,
            active_minimum,
        )

    if policy == "FIXED_40":
        return max(
            0.40,
            active_minimum,
        )

    if policy == "FIXED_50":
        return max(
            0.50,
            active_minimum,
        )

    if policy == "THRESHOLD":
        full_usage = (
            active_full_kv(active)
            / TOTAL_KV_CAPACITY_GB
        )

        desired = 0.0

        if (
            waiting
            and full_usage >= 0.80
        ):
            desired = 0.40

        return max(
            desired,
            active_minimum,
        )

    if policy == "FRONTIER":
        if not waiting:
            return active_minimum

        total_with_next = (
            active_full_kv(active)
            + waiting[0].full_kv_gb
        )

        required = exact_ratio_for_total(
            total_with_next
        )

        desired = discrete_profile(
            required
        )

        return max(
            desired,
            active_minimum,
        )

    raise ValueError(
        f"unknown policy: {policy}"
    )


def effective_kv_gb(
    active: list[ActiveRequest],
    saving_ratio: float,
) -> float:
    return (
        active_full_kv(active)
        * (1.0 - saving_ratio)
    )


def can_admit(
    active: list[ActiveRequest],
    request: Request,
    saving_ratio: float,
) -> bool:
    total_full_kv = (
        active_full_kv(active)
        + request.full_kv_gb
    )

    effective_total = (
        total_full_kv
        * (1.0 - saving_ratio)
    )

    return (
        effective_total
        <= TOTAL_KV_CAPACITY_GB
    )


def percentile95(
    values: list[float],
) -> float:
    if not values:
        return 0.0

    ordered = sorted(values)
    index = int(
        0.95 * (len(ordered) - 1)
    )

    return ordered[index]


def simulate(
    policy: str,
    requests: list[Request],
    slowdown_coefficient: float,
) -> dict:
    arrivals: dict[int, list[Request]] = {}

    for request in requests:
        arrivals.setdefault(
            request.arrival_s,
            [],
        ).append(request)

    active: list[ActiveRequest] = []
    waiting: list[Request] = []

    admission_times: dict[str, int] = {}
    completion_times: dict[str, int] = {}

    profile_history = []
    waiting_history = []

    latest_arrival = max(
        request.arrival_s
        for request in requests
    )

    max_time_s = latest_arrival + 1000

    for now_s in range(
        0,
        max_time_s + 1,
    ):
        still_active = []

        for item in active:
            if item.remaining_work <= 0:
                completion_times[
                    item.request.request_id
                ] = now_s
            else:
                still_active.append(item)

        active = still_active

        waiting.extend(
            arrivals.get(now_s, [])
        )

        profile = choose_profile(
            policy,
            active,
            waiting,
        )

        while waiting:
            request = waiting[0]

            if not can_admit(
                active,
                request,
                profile,
            ):
                break

            waiting.pop(0)

            admission_times[
                request.request_id
            ] = now_s

            active.append(
                ActiveRequest(
                    request=request,
                    admitted_s=now_s,
                    remaining_work=(
                        request.base_work
                    ),
                )
            )

            profile = choose_profile(
                policy,
                active,
                waiting,
            )

        effective_kv = effective_kv_gb(
            active,
            profile,
        )

        if effective_kv > TOTAL_KV_CAPACITY_GB:
            raise RuntimeError(
                f"infeasible state: "
                f"policy={policy}, "
                f"time={now_s}, "
                f"effective_kv="
                f"{effective_kv:.2f} GB"
            )

        profile_history.append(profile)
        waiting_history.append(
            len(waiting)
        )

        slowdown = (
            1.0
            + slowdown_coefficient
            * profile
        )

        service_progress = (
            1.0 / slowdown
        )

        for item in active:
            item.remaining_work -= (
                service_progress
            )

        if (
            now_s >= latest_arrival
            and not active
            and not waiting
        ):
            break

    final_time_s = len(
        profile_history
    )

    waits = []

    for request in requests:
        admitted_s = admission_times.get(
            request.request_id
        )

        if admitted_s is not None:
            waits.append(
                admitted_s
                - request.arrival_s
            )

    response_times = []

    for request in requests:
        completion_s = completion_times.get(
            request.request_id
        )

        if completion_s is not None:
            response_times.append(
                completion_s
                - request.arrival_s
            )

    average_wait_s = (
        sum(waits) / len(waits)
        if waits
        else 0.0
    )

    p95_wait_s = percentile95(waits)

    average_response_s = (
        sum(response_times)
        / len(response_times)
        if response_times
        else 0.0
    )

    p95_response_s = percentile95(
        response_times
    )

    average_profile_percent = (
        sum(profile_history)
        / len(profile_history)
        * 100
        if profile_history
        else 0.0
    )

    completed_requests = len(
        completion_times
    )

    throughput_rps = (
        completed_requests
        / final_time_s
        if final_time_s > 0
        else 0.0
    )

    return {
        "average_wait_s":
            average_wait_s,
        "p95_wait_s":
            p95_wait_s,
        "average_response_s":
            average_response_s,
        "p95_response_s":
            p95_response_s,
        "average_profile_percent":
            average_profile_percent,
        "completed_requests":
            completed_requests,
        "simulation_seconds":
            final_time_s,
        "throughput_rps":
            throughput_rps,
        "average_waiting_queue":
            (
                sum(waiting_history)
                / len(waiting_history)
                if waiting_history
                else 0.0
            ),
    }


def mean(
    values: list[float],
) -> float:
    if not values:
        return 0.0

    return sum(values) / len(values)


def main() -> None:
    raw_rows = []

    for workload_name, builder in (
        WORKLOAD_BUILDERS.items()
    ):
        for alpha in (
            SLOWDOWN_COEFFICIENTS
        ):
            for seed in SEEDS:
                requests = builder(seed)

                for policy in POLICIES:
                    result = simulate(
                        policy,
                        requests,
                        alpha,
                    )

                    raw_rows.append(
                        {
                            "workload":
                                workload_name,
                            "alpha":
                                alpha,
                            "seed":
                                seed,
                            "policy":
                                policy,
                            **result,
                        }
                    )

    summary_rows = []

    for workload_name in (
        WORKLOAD_BUILDERS.keys()
    ):
        for alpha in (
            SLOWDOWN_COEFFICIENTS
        ):
            for policy in POLICIES:
                selected = [
                    row
                    for row in raw_rows
                    if (
                        row["workload"]
                        == workload_name
                        and row["alpha"]
                        == alpha
                        and row["policy"]
                        == policy
                    )
                ]

                summary_rows.append(
                    {
                        "workload":
                            workload_name,
                        "alpha":
                            alpha,
                        "policy":
                            policy,
                        "avg_wait_s":
                            mean(
                                [
                                    row[
                                        "average_wait_s"
                                    ]
                                    for row in selected
                                ]
                            ),
                        "p95_wait_s":
                            mean(
                                [
                                    row[
                                        "p95_wait_s"
                                    ]
                                    for row in selected
                                ]
                            ),
                        "avg_response_s":
                            mean(
                                [
                                    row[
                                        "average_response_s"
                                    ]
                                    for row in selected
                                ]
                            ),
                        "p95_response_s":
                            mean(
                                [
                                    row[
                                        "p95_response_s"
                                    ]
                                    for row in selected
                                ]
                            ),
                        "avg_profile_percent":
                            mean(
                                [
                                    row[
                                        "average_profile_percent"
                                    ]
                                    for row in selected
                                ]
                            ),
                        "throughput_rps":
                            mean(
                                [
                                    row[
                                        "throughput_rps"
                                    ]
                                    for row in selected
                                ]
                            ),
                        "avg_waiting_queue":
                            mean(
                                [
                                    row[
                                        "average_waiting_queue"
                                    ]
                                    for row in selected
                                ]
                            ),
                    }
                )

    output_dir = Path(
        "evaluation/results"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_path = (
        output_dir
        / "optimization_cost_sensitivity_raw.csv"
    )

    summary_path = (
        output_dir
        / "optimization_cost_sensitivity_summary.csv"
    )

    with raw_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(
                raw_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            raw_rows
        )

    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(
                summary_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            summary_rows
        )

    print(
        "=== OPTIMIZATION COST SENSITIVITY ==="
    )

    print(
        "Showing STEADY / BURSTY / MIXED "
        "at alpha = 0.0, 0.5, 1.0"
    )

    print()

    print(
        "workload alpha policy      "
        "avgwait p95wait avgresp "
        "p95resp avgprof throughput"
    )

    for row in summary_rows:
        if row["workload"] == "LOW":
            continue

        if row["alpha"] not in {
            0.0,
            0.5,
            1.0,
        }:
            continue

        print(
            f"{row['workload']:<8}"
            f" {row['alpha']:>4.1f}"
            f" {row['policy']:<11}"
            f" {row['avg_wait_s']:>6.2f}"
            f" {row['p95_wait_s']:>7.2f}"
            f" {row['avg_response_s']:>7.2f}"
            f" {row['p95_response_s']:>7.2f}"
            f" {row['avg_profile_percent']:>7.2f}"
            f" {row['throughput_rps']:>9.4f}"
        )

    print()
    print(
        "alpha is a synthetic slowdown "
        "coefficient, not a measured GPU value."
    )

    print(
        "Service slowdown = "
        "1 + alpha * saving_profile."
    )

    print()
    print(
        f"Raw CSV: {raw_path}"
    )

    print(
        f"Summary CSV: {summary_path}"
    )


if __name__ == "__main__":
    main()