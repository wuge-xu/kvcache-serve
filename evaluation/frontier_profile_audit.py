from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import policy_workload_sweep as base


@dataclass
class AuditResult:
    average_wait_s: float
    p95_wait_s: float
    average_profile_percent: float
    simulation_seconds: int
    profile_counts: Counter


def choose_profile(
    policy: str,
    active: list[base.ActiveRequest],
    waiting: list[base.Request],
) -> float:
    if policy == "FIXED_50":
        active_minimum = base.minimum_active_profile(active)
        return max(0.50, active_minimum)

    return base.choose_profile(
        policy,
        active,
        waiting,
    )


def percentile95(values: list[float]) -> float:
    if not values:
        return 0.0

    ordered = sorted(values)
    index = int(0.95 * (len(ordered) - 1))

    return ordered[index]


def simulate(
    policy: str,
    requests: list[base.Request],
) -> AuditResult:
    arrivals: dict[int, list[base.Request]] = {}

    for request in requests:
        arrivals.setdefault(
            request.arrival_s,
            [],
        ).append(request)

    active: list[base.ActiveRequest] = []
    waiting: list[base.Request] = []

    admission_times: dict[str, int] = {}
    profile_counts: Counter = Counter()

    latest_arrival = max(
        request.arrival_s
        for request in requests
    )

    max_time_s = latest_arrival + 300
    simulation_seconds = 0

    for now_s in range(max_time_s + 1):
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

            if not base.can_admit(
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
                base.ActiveRequest(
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

        effective_kv = base.effective_kv_gb(
            active,
            profile,
        )

        if effective_kv > base.TOTAL_KV_CAPACITY_GB:
            raise RuntimeError(
                f"infeasible state: "
                f"policy={policy}, "
                f"time={now_s}, "
                f"effective_kv={effective_kv:.2f} GB"
            )

        profile_percent = round(
            profile * 100
        )

        profile_counts[
            profile_percent
        ] += 1

        simulation_seconds += 1

        if (
            now_s >= latest_arrival
            and not active
            and not waiting
        ):
            break

    waits = []

    for request in requests:
        admitted_s = admission_times.get(
            request.request_id
        )

        if admitted_s is None:
            continue

        waits.append(
            admitted_s - request.arrival_s
        )

    if waits:
        average_wait_s = (
            sum(waits) / len(waits)
        )
    else:
        average_wait_s = 0.0

    weighted_profile = sum(
        profile * count
        for profile, count in profile_counts.items()
    )

    if simulation_seconds:
        average_profile_percent = (
            weighted_profile
            / simulation_seconds
        )
    else:
        average_profile_percent = 0.0

    return AuditResult(
        average_wait_s=average_wait_s,
        p95_wait_s=percentile95(waits),
        average_profile_percent=(
            average_profile_percent
        ),
        simulation_seconds=(
            simulation_seconds
        ),
        profile_counts=profile_counts,
    )


def mean(values: list[float]) -> float:
    if not values:
        return 0.0

    return sum(values) / len(values)


def main() -> None:
    policies = [
        "FIXED_40",
        "FIXED_50",
        "FRONTIER",
    ]

    rows = []

    for workload_name, builder in (
        base.WORKLOAD_BUILDERS.items()
    ):
        workload_results = {
            policy: []
            for policy in policies
        }

        for seed in base.SEEDS:
            requests = builder(seed)

            for policy in policies:
                result = simulate(
                    policy,
                    requests,
                )

                workload_results[
                    policy
                ].append(result)

        for policy in policies:
            results = workload_results[
                policy
            ]

            profile_percentages = {}

            for profile in [
                0,
                10,
                20,
                30,
                40,
                50,
            ]:
                fractions = []

                for result in results:
                    count = result.profile_counts[
                        profile
                    ]

                    if result.simulation_seconds:
                        fraction = (
                            count
                            / result.simulation_seconds
                            * 100
                        )
                    else:
                        fraction = 0.0

                    fractions.append(fraction)

                profile_percentages[
                    profile
                ] = mean(fractions)

            rows.append(
                {
                    "workload":
                        workload_name,
                    "policy":
                        policy,
                    "avg_wait_s":
                        mean(
                            [
                                result.average_wait_s
                                for result in results
                            ]
                        ),
                    "p95_wait_s":
                        mean(
                            [
                                result.p95_wait_s
                                for result in results
                            ]
                        ),
                    "avg_profile_percent":
                        mean(
                            [
                                result.average_profile_percent
                                for result in results
                            ]
                        ),
                    "p0":
                        profile_percentages[0],
                    "p10":
                        profile_percentages[10],
                    "p20":
                        profile_percentages[20],
                    "p30":
                        profile_percentages[30],
                    "p40":
                        profile_percentages[40],
                    "p50":
                        profile_percentages[50],
                }
            )

    output_dir = Path(
        "evaluation/results"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / "frontier_profile_audit.csv"
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)

    print(
        "=== FRONTIER PROFILE AUDIT ==="
    )

    print(
        "workload policy      avgwait "
        "p95wait avgprof "
        "P0 P10 P20 P30 P40 P50"
    )

    for row in rows:
        print(
            f"{row['workload']:<8}"
            f" {row['policy']:<11}"
            f" {row['avg_wait_s']:>6.2f}"
            f"  {row['p95_wait_s']:>6.2f}"
            f"  {row['avg_profile_percent']:>6.2f}"
            f" {row['p0']:>4.1f}"
            f" {row['p10']:>4.1f}"
            f" {row['p20']:>4.1f}"
            f" {row['p30']:>4.1f}"
            f" {row['p40']:>4.1f}"
            f" {row['p50']:>4.1f}"
        )

    print()
    print(
        "P0-P50 are percentages of simulation "
        "time spent at each KV saving profile."
    )

    print()
    print(
        f"CSV written to: {output_path}"
    )


if __name__ == "__main__":
    main()