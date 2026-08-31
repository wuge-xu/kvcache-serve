from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Request:
    request_id: str
    arrival_s: int
    duration_s: int
    full_kv_gb: float


@dataclass
class ActiveRequest:
    request: Request
    finish_s: int
    admitted_s: int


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
    "THRESHOLD",
    "FRONTIER",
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
                duration_s=rng.randint(6, 10),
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
                duration_s=rng.randint(8, 12),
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
                    duration_s=rng.randint(8, 14),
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
            duration_s = rng.randint(10, 16)
        else:
            kv_gb = rng.uniform(2.0, 4.5)
            duration_s = rng.randint(6, 11)

        requests.append(
            Request(
                request_id=f"M{index + 1}",
                arrival_s=now,
                duration_s=duration_s,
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
    if (
        total_full_kv_gb
        <= TOTAL_KV_CAPACITY_GB + 1e-9
    ):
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
        if ratio + 1e-9 >= required_ratio:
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

        next_profile = discrete_profile(
            exact_ratio_for_total(
                total_with_next
            )
        )

        return max(
            active_minimum,
            next_profile,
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
        <= TOTAL_KV_CAPACITY_GB + 1e-9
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

    profile_history: list[float] = []
    waiting_history: list[int] = []

    previous_profile = 0.0
    profile_switches = 0

    latest_arrival = max(
        request.arrival_s
        for request in requests
    )

    max_time_s = latest_arrival + 300

    for now_s in range(
        0,
        max_time_s + 1,
    ):
        active = [
            item
            for item in active
            if item.finish_s > now_s
        ]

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
                    finish_s=(
                        now_s
                        + request.duration_s
                    ),
                )
            )

            profile = choose_profile(
                policy,
                active,
                waiting,
            )

        used_effective_gb = effective_kv_gb(
            active,
            profile,
        )

        if (
            used_effective_gb
            > TOTAL_KV_CAPACITY_GB + 1e-9
        ):
            raise RuntimeError(
                f"infeasible state: "
                f"policy={policy}, "
                f"time={now_s}, "
                f"effective_kv="
                f"{used_effective_gb:.2f}"
            )

        if (
            abs(
                profile
                - previous_profile
            )
            > 1e-9
        ):
            profile_switches += 1

        previous_profile = profile

        profile_history.append(profile)
        waiting_history.append(
            len(waiting)
        )

        all_arrived = (
            now_s >= latest_arrival
        )

        if (
            all_arrived
            and not active
            and not waiting
        ):
            break

    waits = [
        admission_times[
            request.request_id
        ]
        - request.arrival_s
        for request in requests
        if (
            request.request_id
            in admission_times
        )
    ]

    average_wait_s = (
        sum(waits) / len(waits)
        if waits
        else 0.0
    )

    average_profile_percent = (
        sum(profile_history)
        / len(profile_history)
        * 100
        if profile_history
        else 0.0
    )

    optimization_exposure_percent = (
        sum(
            1
            for ratio in profile_history
            if ratio > 0
        )
        / len(profile_history)
        * 100
        if profile_history
        else 0.0
    )

    aggressive_exposure_percent = (
        sum(
            1
            for ratio in profile_history
            if ratio >= 0.40
        )
        / len(profile_history)
        * 100
        if profile_history
        else 0.0
    )

    return {
        "admitted_requests":
            len(admission_times),
        "average_wait_s":
            average_wait_s,
        "p95_wait_s":
            percentile95(waits),
        "maximum_wait_s":
            max(waits) if waits else 0.0,
        "average_profile_percent":
            average_profile_percent,
        "optimization_exposure_percent":
            optimization_exposure_percent,
        "aggressive_exposure_percent":
            aggressive_exposure_percent,
        "average_waiting_queue":
            (
                sum(waiting_history)
                / len(waiting_history)
                if waiting_history
                else 0.0
            ),
        "profile_switches":
            profile_switches,
        "simulation_seconds":
            len(profile_history),
    }


def mean(
    values: list[float],
) -> float:
    return (
        sum(values) / len(values)
        if values
        else 0.0
    )


def main() -> None:
    raw_rows = []

    for workload_name, builder in (
        WORKLOAD_BUILDERS.items()
    ):
        for seed in SEEDS:
            requests = builder(seed)

            for policy in POLICIES:
                result = simulate(
                    policy,
                    requests,
                )

                raw_rows.append(
                    {
                        "workload":
                            workload_name,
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
        for policy in POLICIES:
            selected = [
                row
                for row in raw_rows
                if (
                    row["workload"]
                    == workload_name
                    and row["policy"]
                    == policy
                )
            ]

            summary_rows.append(
                {
                    "workload":
                        workload_name,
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
                    "avg_profile_percent":
                        mean(
                            [
                                row[
                                    "average_profile_percent"
                                ]
                                for row in selected
                            ]
                        ),
                    "opt_exposure_percent":
                        mean(
                            [
                                row[
                                    "optimization_exposure_percent"
                                ]
                                for row in selected
                            ]
                        ),
                    "aggressive_exposure_percent":
                        mean(
                            [
                                row[
                                    "aggressive_exposure_percent"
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
                    "avg_switches":
                        mean(
                            [
                                row[
                                    "profile_switches"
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
        / "policy_workload_sweep_raw.csv"
    )

    summary_path = (
        output_dir
        / "policy_workload_sweep_summary.csv"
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
        "=== MULTI-WORKLOAD POLICY SWEEP ==="
    )

    print(
        "workload policy       avgwait "
        "p95wait avgprof opt% aggr% "
        "avgqueue switches"
    )

    for row in summary_rows:
        print(
            f"{row['workload']:<8}"
            f" {row['policy']:<12}"
            f" {row['avg_wait_s']:>6.2f}"
            f"  {row['p95_wait_s']:>6.2f}"
            f"  {row['avg_profile_percent']:>6.2f}"
            f" {row['opt_exposure_percent']:>5.1f}"
            f" {row['aggressive_exposure_percent']:>5.1f}"
            f"    {row['avg_waiting_queue']:>6.2f}"
            f"    {row['avg_switches']:>6.1f}"
        )

    print()
    print(
        "All values are synthetic workload "
        "simulation results."
    )

    print(
        "No real GPU compression/pruning "
        "slowdown is modeled yet."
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