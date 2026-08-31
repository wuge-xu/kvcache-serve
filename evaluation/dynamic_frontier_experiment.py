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


TOTAL_KV_CAPACITY_GB = 20.0

SAVING_PROFILES = [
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


def full_active_kv_gb(
    active: list[ActiveRequest],
) -> float:
    return sum(
        item.request.full_kv_gb
        for item in active
    )


def required_profile_for_k_requests(
    active_full_kv_gb: float,
    waiting: list[Request],
    k: int,
) -> float:
    if k <= 0:
        return 0.0

    waiting_kv_gb = sum(
        request.full_kv_gb
        for request in waiting[:k]
    )

    total_required_gb = (
        active_full_kv_gb
        + waiting_kv_gb
    )

    if total_required_gb <= TOTAL_KV_CAPACITY_GB:
        return 0.0

    return max(
        0.0,
        1.0
        - TOTAL_KV_CAPACITY_GB
        / total_required_gb,
    )


def minimum_discrete_profile(
    exact_ratio: float,
) -> str:
    if exact_ratio <= 1e-9:
        return "FULL"

    for ratio in SAVING_PROFILES:
        if ratio + 1e-9 >= exact_ratio:
            return f"{ratio * 100:.0f}%"

    return "UNREACHABLE"


def extra_admissions_at_profile(
    active_full_kv_gb: float,
    waiting: list[Request],
    saving_ratio: float,
) -> int:
    admitted = 0

    for k in range(1, len(waiting) + 1):
        required = required_profile_for_k_requests(
            active_full_kv_gb,
            waiting,
            k,
        )

        if required <= saving_ratio + 1e-9:
            admitted = k
        else:
            break

    return admitted


def main() -> None:
    arrivals: dict[int, list[Request]] = {}

    for request in REQUESTS:
        arrivals.setdefault(
            request.arrival_s,
            [],
        ).append(request)

    active: list[ActiveRequest] = []
    waiting: list[Request] = []

    rows = []

    for now_s in range(0, 31):
        active = [
            item
            for item in active
            if item.finish_s > now_s
        ]

        waiting.extend(
            arrivals.get(now_s, [])
        )

        full_used_gb = full_active_kv_gb(active)

        # Base system runs Full KV.
        # Admit everything that fits without optimization.
        while waiting:
            next_request = waiting[0]

            if (
                full_used_gb
                + next_request.full_kv_gb
                > TOTAL_KV_CAPACITY_GB + 1e-9
            ):
                break

            waiting.pop(0)

            active.append(
                ActiveRequest(
                    request=next_request,
                    finish_s=(
                        now_s
                        + next_request.duration_s
                    ),
                )
            )

            full_used_gb += (
                next_request.full_kv_gb
            )

        free_full_kv_gb = (
            TOTAL_KV_CAPACITY_GB
            - full_used_gb
        )

        if waiting:
            next_request = waiting[0]

            exact_frontier = (
                required_profile_for_k_requests(
                    full_used_gb,
                    waiting,
                    1,
                )
            )

            selected_profile = (
                minimum_discrete_profile(
                    exact_frontier
                )
            )
        else:
            next_request = None
            exact_frontier = 0.0
            selected_profile = "FULL"

        extra_at_10 = extra_admissions_at_profile(
            full_used_gb,
            waiting,
            0.10,
        )

        extra_at_20 = extra_admissions_at_profile(
            full_used_gb,
            waiting,
            0.20,
        )

        extra_at_30 = extra_admissions_at_profile(
            full_used_gb,
            waiting,
            0.30,
        )

        extra_at_40 = extra_admissions_at_profile(
            full_used_gb,
            waiting,
            0.40,
        )

        row = {
            "time_s": now_s,
            "active_count": len(active),
            "waiting_count": len(waiting),
            "full_active_kv_gb":
                full_used_gb,
            "full_free_kv_gb":
                free_full_kv_gb,
            "next_request":
                next_request.request_id
                if next_request
                else "-",
            "next_request_kv_gb":
                next_request.full_kv_gb
                if next_request
                else 0.0,
            "exact_frontier_percent":
                exact_frontier * 100,
            "minimum_profile":
                selected_profile,
            "extra_admit_10pct":
                extra_at_10,
            "extra_admit_20pct":
                extra_at_20,
            "extra_admit_30pct":
                extra_at_30,
            "extra_admit_40pct":
                extra_at_40,
        }

        rows.append(row)

    output_dir = Path("evaluation/results")
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        output_dir
        / "dynamic_admission_frontier.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print(
        "=== DYNAMIC SERVING ADMISSION FRONTIER ==="
    )

    print(
        "time active wait fullKV free "
        "next nextKV frontier profile "
        "+10 +20 +30 +40"
    )

    for row in rows:
        print(
            f"{row['time_s']:>3}s"
            f"    {row['active_count']:>2}"
            f"    {row['waiting_count']:>2}"
            f"    {row['full_active_kv_gb']:>5.1f}"
            f"  {row['full_free_kv_gb']:>4.1f}"
            f"  {row['next_request']:<3}"
            f"   {row['next_request_kv_gb']:>4.1f}"
            f"    "
            f"{row['exact_frontier_percent']:>6.2f}%"
            f"   {row['minimum_profile']:<5}"
            f"    {row['extra_admit_10pct']:>2}"
            f"   {row['extra_admit_20pct']:>2}"
            f"   {row['extra_admit_30pct']:>2}"
            f"   {row['extra_admit_40pct']:>2}"
        )

    print()
    print("Frontier definition:")
    print(
        "p* = max(0, 1 - capacity / "
        "(active_full_kv + waiting_kv))"
    )

    print()
    print(
        "A profile is useful only when it crosses "
        "a new serving admission frontier."
    )

    print()
    print(f"CSV written to: {csv_path}")


if __name__ == "__main__":
    main()