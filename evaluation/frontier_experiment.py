from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WaitingRequest:
    request_id: str
    admission_kv_gb: float


TOTAL_KV_CAPACITY_GB = 20.0

# 当前正在运行的请求已经占用的 KV 空间。
ACTIVE_KV_USED_GB = 18.5

# 当前 KV 中允许通过某种优化策略缩减的部分。
# 第一阶段只把它抽象成一个“可释放内存池”，
# 暂时不绑定 KIVI、SnapKV、FP8 等具体方法。
OPTIMIZABLE_KV_GB = 8.0

WAITING_REQUESTS = [
    WaitingRequest("R1", 2.0),
    WaitingRequest("R2", 1.0),
    WaitingRequest("R3", 2.5),
    WaitingRequest("R4", 0.8),
]

SAVING_RATIOS = [i / 100 for i in range(0, 71, 5)]


def simulate_snapshot(saving_ratio: float) -> dict:
    released_gb = OPTIMIZABLE_KV_GB * saving_ratio

    base_free_gb = TOTAL_KV_CAPACITY_GB - ACTIVE_KV_USED_GB
    available_gb = base_free_gb + released_gb

    admitted = []
    remaining_gb = available_gb

    # 第一版严格按照 FIFO Admission。
    # 如果队首请求放不进去，就停止继续准入。
    for request in WAITING_REQUESTS:
        if request.admission_kv_gb > remaining_gb + 1e-9:
            break

        admitted.append(request.request_id)
        remaining_gb -= request.admission_kv_gb

    return {
        "saving_ratio": saving_ratio,
        "released_gb": released_gb,
        "available_before_admission_gb": available_gb,
        "admitted_count": len(admitted),
        "admitted_requests": ",".join(admitted),
        "remaining_after_admission_gb": remaining_gb,
    }


def calculate_exact_frontiers() -> list[dict]:
    base_free_gb = TOTAL_KV_CAPACITY_GB - ACTIVE_KV_USED_GB

    frontiers = []
    cumulative_requirement_gb = 0.0

    for index, request in enumerate(WAITING_REQUESTS, start=1):
        cumulative_requirement_gb += request.admission_kv_gb

        required_release_gb = max(
            0.0,
            cumulative_requirement_gb - base_free_gb,
        )

        required_saving_ratio = (
            required_release_gb / OPTIMIZABLE_KV_GB
        )

        frontiers.append(
            {
                "admitted_count": index,
                "request_id": request.request_id,
                "required_release_gb": required_release_gb,
                "required_saving_ratio": required_saving_ratio,
            }
        )

    return frontiers


def main() -> None:
    results = [
        simulate_snapshot(ratio)
        for ratio in SAVING_RATIOS
    ]

    output_dir = Path("evaluation/results")
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "admission_frontier.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    print("=== ADMISSION FRONTIER SNAPSHOT ===")
    print(
        f"KV capacity: {TOTAL_KV_CAPACITY_GB:.1f} GB | "
        f"active used: {ACTIVE_KV_USED_GB:.1f} GB | "
        f"base free: "
        f"{TOTAL_KV_CAPACITY_GB - ACTIVE_KV_USED_GB:.1f} GB"
    )
    print(
        f"optimizable KV pool: {OPTIMIZABLE_KV_GB:.1f} GB"
    )
    print()

    print(
        "saving   released   admitted   "
        "requests        remaining"
    )

    for row in results:
        print(
            f"{row['saving_ratio'] * 100:>5.0f}%"
            f"    {row['released_gb']:>5.2f} GB"
            f"       {row['admitted_count']:>2}"
            f"       {row['admitted_requests'] or '-':<12}"
            f"   {row['remaining_after_admission_gb']:>5.2f} GB"
        )

    print()
    print("=== EXACT ADMISSION FRONTIERS ===")

    for frontier in calculate_exact_frontiers():
        print(
            f"{frontier['admitted_count']} request(s): "
            f"release >= "
            f"{frontier['required_release_gb']:.2f} GB "
            f"("
            f"{frontier['required_saving_ratio'] * 100:.2f}% "
            f"of optimizable KV"
            f")"
        )

    print()
    print(f"CSV written to: {csv_path}")


if __name__ == "__main__":
    main()