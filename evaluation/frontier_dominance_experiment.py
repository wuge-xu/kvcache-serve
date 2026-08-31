from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WaitingRequest:
    request_id: str
    admission_kv_gb: float


TOTAL_KV_CAPACITY_GB = 20.0
ACTIVE_KV_USED_GB = 18.5
OPTIMIZABLE_KV_GB = 8.0

WAITING_REQUESTS = [
    WaitingRequest("R1", 2.0),
    WaitingRequest("R2", 1.0),
    WaitingRequest("R3", 2.5),
    WaitingRequest("R4", 0.8),
]


def admitted_count_for_release(released_gb: float) -> int:
    free_gb = (
        TOTAL_KV_CAPACITY_GB
        - ACTIVE_KV_USED_GB
        + released_gb
    )

    admitted = 0

    for request in WAITING_REQUESTS:
        if request.admission_kv_gb > free_gb + 1e-9:
            break

        free_gb -= request.admission_kv_gb
        admitted += 1

    return admitted


def exact_frontiers() -> dict[int, float]:
    base_free_gb = (
        TOTAL_KV_CAPACITY_GB
        - ACTIVE_KV_USED_GB
    )

    frontiers = {0: 0.0}
    cumulative_gb = 0.0

    for count, request in enumerate(
        WAITING_REQUESTS,
        start=1,
    ):
        cumulative_gb += request.admission_kv_gb

        required_release_gb = max(
            0.0,
            cumulative_gb - base_free_gb,
        )

        frontiers[count] = required_release_gb

    return frontiers


def main() -> None:
    frontiers = exact_frontiers()
    rows = []

    for percent in range(0, 71):
        saving_ratio = percent / 100
        released_gb = (
            OPTIMIZABLE_KV_GB * saving_ratio
        )

        admitted_count = admitted_count_for_release(
            released_gb
        )

        minimum_effective_release_gb = frontiers[
            admitted_count
        ]

        excess_release_gb = max(
            0.0,
            released_gb
            - minimum_effective_release_gb,
        )

        excess_ratio = (
            excess_release_gb
            / OPTIMIZABLE_KV_GB
        )

        rows.append(
            {
                "saving_percent": percent,
                "released_gb": released_gb,
                "admitted_count": admitted_count,
                "minimum_effective_release_gb":
                    minimum_effective_release_gb,
                "excess_release_gb":
                    excess_release_gb,
                "excess_saving_percent":
                    excess_ratio * 100,
            }
        )

    output_dir = Path("evaluation/results")
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        output_dir
        / "admission_frontier_dominance.csv"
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

    print("=== EXACT ADMISSION FRONTIERS ===")

    for admitted_count, release_gb in frontiers.items():
        if admitted_count == 0:
            continue

        ratio = release_gb / OPTIMIZABLE_KV_GB

        print(
            f"{admitted_count} request(s): "
            f"{release_gb:.2f} GB "
            f"({ratio * 100:.2f}%)"
        )

    print()
    print("=== REPRESENTATIVE OPERATING POINTS ===")
    print(
        "saving   released   admitted   "
        "minimum-effective   excess"
    )

    representative = {
        0,
        5,
        7,
        10,
        19,
        20,
        25,
        30,
        40,
        45,
        50,
        55,
        60,
        65,
        70,
    }

    for row in rows:
        if row["saving_percent"] not in representative:
            continue

        print(
            f"{row['saving_percent']:>5}%"
            f"    {row['released_gb']:>5.2f} GB"
            f"       {row['admitted_count']:>2}"
            f"          "
            f"{row['minimum_effective_release_gb']:>5.2f} GB"
            f"         "
            f"{row['excess_release_gb']:>5.2f} GB"
        )

    print()
    print("=== DOMINANCE INTERPRETATION ===")
    print(
        "For the same admitted_count, any stronger "
        "KV optimization that releases additional memory "
        "without crossing the next admission frontier "
        "provides no additional admission benefit."
    )

    print()
    print(f"CSV written to: {csv_path}")


if __name__ == "__main__":
    main()