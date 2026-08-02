import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


WORKLOAD_ORDER = [
    "short_prompt",
    "medium_prompt",
    "long_prompt",
]

WORKLOAD_LABELS = {
    "short_prompt": "短提示词",
    "medium_prompt": "中等提示词",
    "long_prompt": "长提示词",
}


def find_chinese_font():
    candidates = [
        "/mnt/c/Windows/Fonts/msyh.ttc",
        "/mnt/c/Windows/Fonts/msyh.ttf",
        "/mnt/c/Windows/Fonts/simhei.ttf",
        "/mnt/c/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]

    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return FontProperties(fname=str(path))

    return None


def build_font_kwargs(font):
    if font is None:
        return {}
    return {"fontproperties": font}


def reorder_comparisons(comparisons):
    by_name = {
        item["workload"]: item
        for item in comparisons
    }

    ordered = []
    for workload in WORKLOAD_ORDER:
        if workload in by_name:
            ordered.append(by_name[workload])

    return ordered


def annotate_bars(bars, fmt, font):
    font_kwargs = build_font_kwargs(font)

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            fmt.format(height),
            ha="center",
            va="bottom",
            **font_kwargs,
        )


def generate_kv_tokens_chart(comparisons, output_dir, font):
    labels = [
        WORKLOAD_LABELS[item["workload"]]
        for item in comparisons
    ]
    full_values = [
        item["full_avg_kv_cache_tokens"]
        for item in comparisons
    ]
    sliding_values = [
        item["sliding_avg_kv_cache_tokens"]
        for item in comparisons
    ]

    x = list(range(len(labels)))
    width = 0.35
    font_kwargs = build_font_kwargs(font)

    plt.figure(figsize=(14.2, 8.8))

    full_bars = plt.bar(
        [i - width / 2 for i in x],
        full_values,
        width=width,
        label="Full 策略",
    )
    sliding_bars = plt.bar(
        [i + width / 2 for i in x],
        sliding_values,
        width=width,
        label="滑动窗口策略",
    )

    plt.xticks(x, labels, **font_kwargs)
    plt.ylabel("平均 KV Cache Token 数", **font_kwargs)
    plt.xlabel("工作负载", **font_kwargs)
    plt.title("不同工作负载下 KV Cache Token 对比", **font_kwargs)

    if font is None:
        plt.legend()
    else:
        plt.legend(prop=font)

    annotate_bars(full_bars, "{:.1f}", font)
    annotate_bars(sliding_bars, "{:.1f}", font)

    plt.tight_layout()
    output_path = output_dir / "kv_cache_tokens_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


def generate_memory_reduction_chart(comparisons, output_dir, font):
    labels = [
        WORKLOAD_LABELS[item["workload"]]
        for item in comparisons
    ]
    reduction_values = [
        item["kv_memory_reduction_pct"]
        for item in comparisons
    ]

    x = list(range(len(labels)))
    font_kwargs = build_font_kwargs(font)

    plt.figure(figsize=(14.2, 8.8))
    bars = plt.bar(x, reduction_values)

    plt.xticks(x, labels, **font_kwargs)
    plt.ylabel("KV Cache 内存降低比例（%）", **font_kwargs)
    plt.xlabel("工作负载", **font_kwargs)
    plt.title("滑动窗口策略的 KV Cache 内存降低比例", **font_kwargs)

    annotate_bars(bars, "{:.2f}%", font)

    plt.tight_layout()
    output_path = output_dir / "kv_cache_memory_reduction.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


def generate_latency_chart(comparisons, output_dir, font):
    labels = [
        WORKLOAD_LABELS[item["workload"]]
        for item in comparisons
    ]
    full_values = [
        item["full_avg_latency_ms"]
        for item in comparisons
    ]
    sliding_values = [
        item["sliding_avg_latency_ms"]
        for item in comparisons
    ]

    x = list(range(len(labels)))
    width = 0.35
    font_kwargs = build_font_kwargs(font)

    plt.figure(figsize=(14.2, 8.8))

    full_bars = plt.bar(
        [i - width / 2 for i in x],
        full_values,
        width=width,
        label="Full 策略",
    )
    sliding_bars = plt.bar(
        [i + width / 2 for i in x],
        sliding_values,
        width=width,
        label="滑动窗口策略",
    )

    plt.xticks(x, labels, **font_kwargs)
    plt.ylabel("平均延迟（毫秒）", **font_kwargs)
    plt.xlabel("工作负载", **font_kwargs)
    plt.title("不同工作负载下平均延迟对比", **font_kwargs)

    if font is None:
        plt.legend()
    else:
        plt.legend(prop=font)

    annotate_bars(full_bars, "{:.2f}", font)
    annotate_bars(sliding_bars, "{:.2f}", font)

    plt.tight_layout()
    output_path = output_dir / "latency_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary",
        required=True,
        help="policy_comparison_summary.json 文件路径",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="输出图片目录",
    )
    args = parser.parse_args()

    summary_path = Path(args.summary)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(
        summary_path.read_text(encoding="utf-8")
    )
    comparisons = reorder_comparisons(data["comparisons"])

    plt.rcParams["axes.unicode_minus"] = False

    font = find_chinese_font()
    if font is not None:
        print("[PASS] 使用中文字体生成图表")
    else:
        print("[WARN] 未找到中文字体，中文可能显示为方块")

    outputs = []
    outputs.append(
        generate_kv_tokens_chart(
            comparisons,
            output_dir,
            font,
        )
    )
    outputs.append(
        generate_memory_reduction_chart(
            comparisons,
            output_dir,
            font,
        )
    )
    outputs.append(
        generate_latency_chart(
            comparisons,
            output_dir,
            font,
        )
    )

    print("[PASS] 中文图表已生成")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()