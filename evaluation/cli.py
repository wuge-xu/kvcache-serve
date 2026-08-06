import argparse
import json
import re
from pathlib import Path
from typing import Any

from evaluation.models import (
    EvaluationRunMetadata,
)
from evaluation.runner import (
    create_run_id,
    load_dataset,
    make_http_sender,
    run_evaluation,
    save_run_output,
)


def parse_json_object(
    raw_value: str,
) -> dict[str, Any]:
    """Parse a command-line JSON object."""

    try:
        value = json.loads(raw_value)
    except json.JSONDecodeError as error:
        raise ValueError(
            "kv-policy-config must be valid JSON"
        ) from error

    if not isinstance(value, dict):
        raise ValueError(
            "kv-policy-config must be a JSON object"
        )

    return value


def sanitize_file_component(
    value: str,
) -> str:
    """Convert metadata into a portable filename component."""

    normalized = re.sub(
        r"[^a-zA-Z0-9._-]+",
        "_",
        value.strip(),
    )

    normalized = normalized.strip(
        "._-"
    )

    return normalized or "evaluation"


def build_output_path(
    output_dir: str | Path,
    *,
    dataset_name: str,
    kv_policy: str,
    run_id: str,
) -> Path:
    """Build the JSON output path for one evaluation run."""

    filename = "_".join(
        [
            sanitize_file_component(
                dataset_name
            ),
            sanitize_file_component(
                kv_policy
            ),
            sanitize_file_component(
                run_id
            ),
        ]
    )

    return Path(output_dir) / f"{filename}.json"


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Run KVCache-Serve quality evaluation "
            "against the existing /chat API"
        )
    )

    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to a versioned evaluation dataset",
    )

    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:18000",
        help="KVCache-Serve API base URL",
    )

    parser.add_argument(
        "--model",
        default="local-llm",
        help="Model name forwarded to /chat",
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32,
        help="Maximum generated tokens per request",
    )

    parser.add_argument(
        "--kv-policy",
        default="full",
        help="KV Cache policy name",
    )

    parser.add_argument(
        "--kv-policy-config",
        default="{}",
        help="KV Cache policy configuration as JSON",
    )

    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of repetitions per sample",
    )

    parser.add_argument(
        "--pass-threshold",
        type=float,
        default=1.0,
        help="Quality pass threshold from 0 to 1",
    )

    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=120.0,
        help="HTTP timeout for each request",
    )

    parser.add_argument(
        "--output-dir",
        default="evaluation/results",
        help="Directory used for run JSON files",
    )

    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional explicit run identifier",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional experiment seed metadata",
    )

    parser.add_argument(
        "--notes",
        default=None,
        help="Optional notes stored in run metadata",
    )

    return parser


def validate_arguments(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Validate numeric options and policy configuration."""

    if args.max_tokens <= 0:
        parser.error(
            "max-tokens must be positive"
        )

    if args.repeat <= 0:
        parser.error(
            "repeat must be positive"
        )

    if args.timeout_seconds <= 0:
        parser.error(
            "timeout-seconds must be positive"
        )

    if not 0 <= args.pass_threshold <= 1:
        parser.error(
            "pass-threshold must be between 0 and 1"
        )

    try:
        return parse_json_object(
            args.kv_policy_config
        )
    except ValueError as error:
        parser.error(str(error))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    kv_policy_config = validate_arguments(
        parser,
        args,
    )

    dataset = load_dataset(
        args.dataset
    )

    run_id = (
        args.run_id
        or create_run_id(
            dataset.dataset_name
        )
    )

    run = EvaluationRunMetadata(
        run_id=run_id,
        dataset_name=dataset.dataset_name,
        dataset_version=dataset.dataset_version,
        model=args.model,
        max_tokens=args.max_tokens,
        kv_policy=args.kv_policy,
        kv_policy_config=(
            kv_policy_config
        ),
        repeat=args.repeat,
        seed=args.seed,
        notes=args.notes,
        metadata={
            "base_url": args.base_url,
            "dataset_path": str(
                Path(args.dataset)
            ),
            "pass_threshold": (
                args.pass_threshold
            ),
            "timeout_seconds": (
                args.timeout_seconds
            ),
        },
    )

    request_sender = make_http_sender(
        args.base_url,
        timeout_seconds=(
            args.timeout_seconds
        ),
    )

    print(
        "========== KVCache-Serve Evaluation =========="
    )
    print(
        f"Dataset:       "
        f"{dataset.dataset_name}"
    )
    print(
        f"Version:       "
        f"{dataset.dataset_version}"
    )
    print(
        f"Samples:       "
        f"{len(dataset.samples)}"
    )
    print(
        f"Repeat:        "
        f"{run.repeat}"
    )
    print(
        f"Requests:      "
        f"{len(dataset.samples) * run.repeat}"
    )
    print(
        f"Model:         "
        f"{run.model}"
    )
    print(
        f"KV policy:     "
        f"{run.kv_policy}"
    )
    print(
        "Policy config: "
        + json.dumps(
            run.kv_policy_config,
            ensure_ascii=False,
        )
    )
    print(
        f"Pass threshold:"
        f" {args.pass_threshold}"
    )
    print(
        f"Run ID:        "
        f"{run.run_id}"
    )
    print(
        "=============================================="
    )

    output = run_evaluation(
        dataset,
        run,
        request_sender,
        pass_threshold=(
            args.pass_threshold
        ),
    )

    output_path = build_output_path(
        args.output_dir,
        dataset_name=(
            dataset.dataset_name
        ),
        kv_policy=run.kv_policy,
        run_id=run.run_id,
    )

    save_run_output(
        output_path,
        output,
    )

    print()
    print(
        "=============== Summary ==============="
    )
    print(
        output.summary.model_dump_json(
            indent=2
        )
    )
    print(
        "======================================="
    )

    for result in output.results:
        status = (
            "PASS"
            if (
                result.success
                and result.quality
                and result.quality.passed
            )
            else (
                "FAIL"
                if result.success
                else "ERROR"
            )
        )

        score = (
            result.quality.overall_score
            if result.quality
            else None
        )

        print(
            f"[{status}] "
            f"sample={result.sample_id} "
            f"score={score} "
            f"error={result.error}"
        )

    print()
    print(
        f"JSON saved to: {output_path}"
    )


if __name__ == "__main__":
    main()