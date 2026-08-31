from __future__ import annotations

import csv
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


RESULT_DIR = Path("evaluation/results")
FIGURE_DIR = RESULT_DIR / "figures"

SENSITIVITY_CSV = (
    RESULT_DIR
    / "optimization_cost_sensitivity_summary.csv"
)

AUDIT_CSV = (
    RESULT_DIR
    / "frontier_profile_audit.csv"
)


WORKLOADS = [
    "STEADY",
    "BURSTY",
    "MIXED",
]


POLICIES = [
    "FULL",
    "FIXED_20",
    "FIXED_40",
    "FIXED_50",
    "THRESHOLD",
    "FRONTIER",
]


POLICY_LABELS = {
    "FULL": "完整KV",
    "FIXED_20": "固定20%",
    "FIXED_40": "固定40%",
    "FIXED_50": "固定50%",
    "THRESHOLD": "阈值策略",
    "FRONTIER": "准入前沿感知策略",
}


WORKLOAD_LABELS = {
    "LOW": "低负载",
    "STEADY": "稳定负载",
    "BURSTY": "突发负载",
    "MIXED": "混合负载",
}


def find_chinese_font() -> FontProperties:
    result = subprocess.run(
        [
            "fc-match",
            "-f",
            "%{file}",
            "Noto Sans CJK SC",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    font_path = result.stdout.strip()

    if not font_path:
        raise RuntimeError(
            "未找到 Noto Sans CJK 字体"
        )

    print(
        f"使用中文字体：{font_path}"
    )

    return FontProperties(
        fname=font_path
    )


CHINESE_FONT = find_chinese_font()


def set_axis_font(ax) -> None:
    for label in ax.get_xticklabels():
        label.set_fontproperties(
            CHINESE_FONT
        )

    for label in ax.get_yticklabels():
        label.set_fontproperties(
            CHINESE_FONT
        )


def load_csv(
    path: Path,
) -> list[dict]:
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return list(
            csv.DictReader(file)
        )


def save_figure(
    output_path: Path,
) -> None:
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close()


def plot_response_sensitivity(
    rows: list[dict],
    workload: str,
) -> None:
    selected = [
        row
        for row in rows
        if row["workload"] == workload
    ]

    grouped = defaultdict(list)

    for row in selected:
        grouped[
            row["policy"]
        ].append(row)

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for policy in POLICIES:
        policy_rows = sorted(
            grouped[policy],
            key=lambda row: float(
                row["alpha"]
            ),
        )

        x = [
            float(row["alpha"])
            for row in policy_rows
        ]

        y = [
            float(
                row["avg_response_s"]
            )
            for row in policy_rows
        ]

        ax.plot(
            x,
            y,
            marker="o",
            label=POLICY_LABELS[
                policy
            ],
        )

    ax.set_xlabel(
        "合成减速系数 α",
        fontproperties=CHINESE_FONT,
        fontsize=12,
    )

    ax.set_ylabel(
        "平均响应时间（秒）",
        fontproperties=CHINESE_FONT,
        fontsize=12,
    )

    ax.set_title(
        (
            f"{WORKLOAD_LABELS[workload]}："
            "不同KV优化代价下的平均响应时间"
        ),
        fontproperties=CHINESE_FONT,
        fontsize=14,
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    ax.legend(
        prop=CHINESE_FONT,
    )

    set_axis_font(ax)

    output_path = (
        FIGURE_DIR
        / (
            f"{workload.lower()}_"
            "response_sensitivity.png"
        )
    )

    save_figure(
        output_path
    )


def plot_throughput_sensitivity(
    rows: list[dict],
    workload: str,
) -> None:
    selected = [
        row
        for row in rows
        if row["workload"] == workload
    ]

    grouped = defaultdict(list)

    for row in selected:
        grouped[
            row["policy"]
        ].append(row)

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for policy in POLICIES:
        policy_rows = sorted(
            grouped[policy],
            key=lambda row: float(
                row["alpha"]
            ),
        )

        x = [
            float(row["alpha"])
            for row in policy_rows
        ]

        y = [
            float(
                row["throughput_rps"]
            )
            for row in policy_rows
        ]

        ax.plot(
            x,
            y,
            marker="o",
            label=POLICY_LABELS[
                policy
            ],
        )

    ax.set_xlabel(
        "合成减速系数 α",
        fontproperties=CHINESE_FONT,
        fontsize=12,
    )

    ax.set_ylabel(
        "轨迹完成吞吐率",
        fontproperties=CHINESE_FONT,
        fontsize=12,
    )

    ax.set_title(
        (
            f"{WORKLOAD_LABELS[workload]}："
            "不同KV优化代价下的完成吞吐率"
        ),
        fontproperties=CHINESE_FONT,
        fontsize=14,
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    ax.legend(
        prop=CHINESE_FONT,
    )

    set_axis_font(ax)

    output_path = (
        FIGURE_DIR
        / (
            f"{workload.lower()}_"
            "throughput_sensitivity.png"
        )
    )

    save_figure(
        output_path
    )


def plot_frontier_profile_distribution(
    rows: list[dict],
) -> None:
    frontier_rows = [
        row
        for row in rows
        if row["policy"]
        == "FRONTIER"
    ]

    order = {
        "LOW": 0,
        "STEADY": 1,
        "BURSTY": 2,
        "MIXED": 3,
    }

    frontier_rows = sorted(
        frontier_rows,
        key=lambda row: order[
            row["workload"]
        ],
    )

    workloads = [
        WORKLOAD_LABELS[
            row["workload"]
        ]
        for row in frontier_rows
    ]

    profiles = [
        ("完整KV", "p0"),
        ("节省10%", "p10"),
        ("节省20%", "p20"),
        ("节省30%", "p30"),
        ("节省40%", "p40"),
        ("节省50%", "p50"),
    ]

    bottom = [
        0.0
        for _ in workloads
    ]

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for label, key in profiles:
        values = [
            float(row[key])
            for row in frontier_rows
        ]

        ax.bar(
            workloads,
            values,
            bottom=bottom,
            label=label,
        )

        bottom = [
            old + value
            for old, value
            in zip(
                bottom,
                values,
            )
        ]

    ax.set_xlabel(
        "工作负载类型",
        fontproperties=CHINESE_FONT,
        fontsize=12,
    )

    ax.set_ylabel(
        "仿真时间占比（%）",
        fontproperties=CHINESE_FONT,
        fontsize=12,
    )

    ax.set_title(
        "准入前沿感知策略的KV优化档位分布",
        fontproperties=CHINESE_FONT,
        fontsize=14,
    )

    ax.set_ylim(
        0,
        100,
    )

    ax.legend(
        title="KV优化档位",
        prop=CHINESE_FONT,
        title_fontproperties=(
            CHINESE_FONT
        ),
    )

    set_axis_font(ax)

    output_path = (
        FIGURE_DIR
        / "frontier_profile_distribution.png"
    )

    save_figure(
        output_path
    )


def main() -> None:
    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    sensitivity_rows = load_csv(
        SENSITIVITY_CSV
    )

    audit_rows = load_csv(
        AUDIT_CSV
    )

    for workload in WORKLOADS:
        plot_response_sensitivity(
            sensitivity_rows,
            workload,
        )

        plot_throughput_sensitivity(
            sensitivity_rows,
            workload,
        )

    plot_frontier_profile_distribution(
        audit_rows
    )

    figures = sorted(
        FIGURE_DIR.glob("*.png")
    )

    print()
    print(
        "=== 中文实验图生成完成 ==="
    )

    for path in figures:
        print(path)

    print()

    print(
        f"图片总数：{len(figures)}"
    )


if __name__ == "__main__":
    main()