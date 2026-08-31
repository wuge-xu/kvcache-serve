from __future__ import annotations

import csv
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

REQUESTS = [
    Request("R1", 0, 10, 6.0),
    Request("R2", 0, 12, 6.0),
    Request("R3", 1, 14, 5.0),
    Request("R4", 3, 8, 4.0),
    Request("R5", 4, 7, 3.0),
    Request("R6", 5, 8, 5.0),
    Request("R7", 17, 8, 7.0),
    Request("R8", 18, 8, 7.0),
    Request("R9", 19, 8, 7.0),
]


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


def frontier_profile(
    active: list[ActiveRequest],
    waiting: list[Request],
) -> float:
    active_minimum = minimum_active_profile(
        active
    )

    if not waiting:
        return active_minimum

    total_with_next = (
        active_full_kv(active)
        + waiting[0].full_kv_gb
    )

    next_required = exact_ratio_for_total(
        total_with_next
    )

    next_profile = discrete_profile(
        next_required
    )

    return max(
        active_minimum,
        next_profile,
    )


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
        return frontier_profile(
            active,
            waiting,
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


def simulate(
    policy: str,
) -> tuple[dict, list[dict]]:
    arrivals: dict[int, list[Request]] = {}

    for request in REQUESTS:
        arrivals.setdefault(
            request.arrival_s,
            [],
        ).append(request)

    active: list[ActiveRequest] = []
    waiting: list[Request] = []

    admission_times: dict[str, int] = {}

    profile_history: list[float] = []
    timeline: list[dict] = []

    previous_profile = 0.0
    profile_switches = 0

    end_time_s = 40

    for now_s in range(end_time_s + 1):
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

            # After every admission, recompute the
            # lightest feasible profile.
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
                f"Infeasible state at t={now_s}: "
                f"policy={policy}, "
                f"effective_kv="
                f"{used_effective_gb:.2f} GB, "
                f"profile={profile:.2f}"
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

        timeline.append(
            {
                "policy": policy,
                "time_s": now_s,
                "profile_percent":
                    profile * 100,
                "active_count":
                    len(active),
                "waiting_count":
                    len(waiting),
                "full_active_kv_gb":
                    active_full_kv(active),
                "effective_kv_gb":
                    used_effective_gb,
            }
        )

    waits = []

    for request in REQUESTS:
        admitted_s = admission_times.get(
            request.request_id
        )

        if admitted_s is None:
            continue

        waits.append(
            admitted_s
            - request.arrival_s
        )

    average_wait_s = (
        sum(waits) / len(waits)
        if waits
        else 0.0
    )

    maximum_wait_s = (
        max(waits)
        if waits
        else 0.0
    )

    average_profile_percent = (
        sum(profile_history)
        / len(profile_history)
        * 100
    )

    optimization_exposure = sum(
        1
        for ratio in profile_history
        if ratio > 0
    )

    aggressive_exposure = sum(
        1
        for ratio in profile_history
        if ratio >= 0.40
    )

    maximum_profile_percent = (
        max(profile_history) * 100
        if profile_history
        else 0.0
    )

    summary = {
        "policy": policy,
        "admitted_requests":
            len(admission_times),
        "average_wait_s":
            average_wait_s,
        "maximum_wait_s":
            maximum_wait_s,
        "average_profile_percent":
            average_profile_percent,
        "maximum_profile_percent":
            maximum_profile_percent,
        "optimization_exposure_s":
            optimization_exposure,
        "aggressive_exposure_s":
            aggressive_exposure,
        "profile_switches":
            profile_switches,
    }

    return summary, timeline


def main() -> None:
    policies = [
        "FULL",
        "FIXED_20",
        "FIXED_40",
        "THRESHOLD",
        "FRONTIER",
    ]

    summaries = []
    timeline_rows = []

    for policy in policies:
        summary, timeline = simulate(
            policy
        )

        summaries.append(summary)
        timeline_rows.extend(timeline)

    output_dir = Path(
        "evaluation/results"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        output_dir
        / "policy_admission_summary.csv"
    )

    timeline_path = (
        output_dir
        / "policy_admission_timeline.csv"
    )

    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(
                summaries[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(summaries)

    with timeline_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(
                timeline_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            timeline_rows
        )

    print(
        "=== CORRECTED POLICY "
        "ADMISSION COMPARISON ==="
    )

    print(
        "policy       admitted avg-wait "
        "max-wait avg-prof max-prof "
        "opt-time aggressive switches"
    )

    for row in summaries:
        print(
            f"{row['policy']:<12}"
            f"{row['admitted_requests']:>4}"
            f"      "
            f"{row['average_wait_s']:>6.2f}s"
            f"    "
            f"{row['maximum_wait_s']:>5.1f}s"
            f"    "
            f"{row['average_profile_percent']:>6.2f}%"
            f"   "
            f"{row['maximum_profile_percent']:>6.1f}%"
            f"     "
            f"{row['optimization_exposure_s']:>3}s"
            f"       "
            f"{row['aggressive_exposure_s']:>3}s"
            f"      "
            f"{row['profile_switches']:>3}"
        )

    print()
    print(
        "Feasibility invariant:"
    )
    print(
        "effective active KV must never "
        "exceed total KV capacity."
    )

    print()
    print(
        "This experiment still models "
        "admission behavior only."
    )

    print(
        "Real compression/pruning slowdown "
        "is NOT included yet."
    )

    print()
    print(
        f"Summary CSV: {summary_path}"
    )

    print(
        f"Timeline CSV: {timeline_path}"
    )


if __name__ == "__main__":
    main()