from __future__ import annotations

# Phase 4 workload generator: transformers is imported lazily.

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


DEFAULT_TARGETS = (2048, 4096, 7680)
DEFAULT_PROMPT_COUNT = 64

DEFAULT_FILLER = " data"
DEFAULT_SUFFIX = "\nReturn only: OK"


@dataclass(frozen=True)
class WorkloadMetadata:
    schema_version: str
    name: str
    model: str
    target_prompt_tokens: int
    prompt_count: int
    thinking_enabled: bool
    add_generation_prompt: bool
    filler: str
    suffix: str


class ExactPromptBuilder:
    def __init__(
        self,
        tokenizer: Any,
        *,
        model_name: str,
        filler: str = DEFAULT_FILLER,
        suffix: str = DEFAULT_SUFFIX,
    ) -> None:
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.filler = filler
        self.suffix = suffix

    def render(self, content: str) -> str:
        messages = [
            {
                "role": "user",
                "content": content,
            }
        ]

        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def token_count(self, content: str) -> int:
        rendered = self.render(content)

        encoded = self.tokenizer(
            rendered,
            add_special_tokens=False,
        )

        return len(encoded["input_ids"])

    def build_prefix(
        self,
        *,
        target: int,
        index: int,
    ) -> str:
        seed = hashlib.sha256(
            f"{self.model_name}:{target}:{index}".encode("utf-8")
        ).hexdigest()

        return (
            f"{seed}\n"
            f"Long-context KV-cache pressure benchmark target={target} "
            f"sample={index}.\n"
        )

    def build_content(
        self,
        *,
        prefix: str,
        filler_repeat: int,
    ) -> str:
        return (
            prefix
            + self.filler * filler_repeat
            + self.suffix
        )

    def find_exact_repeat(
        self,
        *,
        prefix: str,
        target: int,
    ) -> int:
        if target <= 0:
            raise ValueError(
                f"target must be positive, got {target}"
            )

        base_tokens = self.token_count(
            self.build_content(
                prefix=prefix,
                filler_repeat=0,
            )
        )

        if base_tokens > target:
            raise ValueError(
                "prompt metadata already exceeds target token count: "
                f"base={base_tokens}, target={target}"
            )

        lo = 0
        hi = 1

        while True:
            count = self.token_count(
                self.build_content(
                    prefix=prefix,
                    filler_repeat=hi,
                )
            )

            if count >= target:
                break

            lo = hi
            hi *= 2

            if hi > target * 4:
                raise RuntimeError(
                    "failed to find an upper bound for exact "
                    f"target={target}"
                )

        while lo <= hi:
            mid = (lo + hi) // 2

            count = self.token_count(
                self.build_content(
                    prefix=prefix,
                    filler_repeat=mid,
                )
            )

            if count == target:
                return mid

            if count < target:
                lo = mid + 1
            else:
                hi = mid - 1

        search_start = max(0, hi - 64)
        search_end = lo + 64

        for repeat in range(
            search_start,
            search_end + 1,
        ):
            count = self.token_count(
                self.build_content(
                    prefix=prefix,
                    filler_repeat=repeat,
                )
            )

            if count == target:
                return repeat

        raise RuntimeError(
            "cannot construct an exact prompt for "
            f"target={target}; nearest search range "
            f"was repeat={search_start}..{search_end}"
        )

    def build_prompt(
        self,
        *,
        target: int,
        index: int,
    ) -> str:
        prefix = self.build_prefix(
            target=target,
            index=index,
        )

        repeat = self.find_exact_repeat(
            prefix=prefix,
            target=target,
        )

        content = self.build_content(
            prefix=prefix,
            filler_repeat=repeat,
        )

        actual = self.token_count(content)

        if actual != target:
            raise RuntimeError(
                "exact token validation failed: "
                f"target={target}, actual={actual}, "
                f"index={index}"
            )

        return content


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate exact-token long-context workloads "
            "for KV-cache pressure benchmarks."
        )
    )

    parser.add_argument(
        "--model",
        required=True,
        help=(
            "Tokenizer model name or local model directory."
        ),
    )

    parser.add_argument(
        "--model-name",
        default="",
        help=(
            "Logical model name stored in workload metadata. "
            "Defaults to --model."
        ),
    )

    parser.add_argument(
        "--targets",
        type=int,
        nargs="+",
        default=list(DEFAULT_TARGETS),
        help=(
            "Exact prompt-token targets after applying the "
            "chat template."
        ),
    )

    parser.add_argument(
        "--prompt-count",
        type=int,
        default=DEFAULT_PROMPT_COUNT,
        help="Number of prompts generated for each target.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help=(
            "Directory used to store generated workload JSON files."
        ),
    )

    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load tokenizer only from local files.",
    )

    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.prompt_count <= 0:
        raise ValueError(
            "--prompt-count must be greater than zero"
        )

    if not args.targets:
        raise ValueError(
            "--targets must contain at least one target"
        )

    invalid_targets = [
        target
        for target in args.targets
        if target <= 0
    ]

    if invalid_targets:
        raise ValueError(
            "all targets must be positive: "
            f"{invalid_targets}"
        )


def load_tokenizer(
    model: str,
    *,
    local_files_only: bool,
) -> Any:
    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "transformers is required to generate real workloads. "
            "Install or activate the project environment containing "
            "transformers before running the generator."
        ) from exc

    return AutoTokenizer.from_pretrained(
        model,
        local_files_only=local_files_only,
    )


def write_workload(
    *,
    output_dir: Path,
    metadata: WorkloadMetadata,
    prompts: list[str],
) -> Path:
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / f"long_context_{metadata.target_prompt_tokens}.json"
    )

    payload = {
        "metadata": asdict(metadata),
        "prompts": prompts,
    }

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=2,
        )

        file.write("\n")

    return output_path


def main() -> None:
    args = parse_args()
    validate_args(args)

    logical_model_name = (
        args.model_name
        if args.model_name
        else args.model
    )

    tokenizer = load_tokenizer(
        args.model,
        local_files_only=args.local_files_only,
    )

    builder = ExactPromptBuilder(
        tokenizer,
        model_name=logical_model_name,
    )

    print("===== LONG CONTEXT WORKLOAD GENERATOR =====")
    print(f"model={logical_model_name}")
    print(f"tokenizer={tokenizer.name_or_path}")
    print(f"targets={args.targets}")
    print(f"prompt_count={args.prompt_count}")
    print()

    for target in args.targets:
        prompts = [
            builder.build_prompt(
                target=target,
                index=index,
            )
            for index in range(
                args.prompt_count
            )
        ]

        counts = [
            builder.token_count(prompt)
            for prompt in prompts
        ]

        metadata = WorkloadMetadata(
            schema_version="1.0",
            name=f"long-context-{target}",
            model=logical_model_name,
            target_prompt_tokens=target,
            prompt_count=len(prompts),
            thinking_enabled=False,
            add_generation_prompt=True,
            filler=builder.filler,
            suffix=builder.suffix,
        )

        output_path = write_workload(
            output_dir=args.output_dir,
            metadata=metadata,
            prompts=prompts,
        )

        print(
            f"target={target} "
            f"prompts={len(prompts)} "
            f"min={min(counts)} "
            f"max={max(counts)} "
            f"exact={all(count == target for count in counts)} "
            f"file={output_path}"
        )

    print()
    print("===== COMPLETE =====")


if __name__ == "__main__":
    main()
