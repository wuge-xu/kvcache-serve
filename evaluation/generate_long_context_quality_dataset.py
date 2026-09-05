from __future__ import annotations

import json
from pathlib import Path


OUTPUT = (
    Path(__file__).parent
    / "datasets"
    / "long_context_quality_v1.json"
)


ANSWER = "BLUE-ORBIT-42"


def build_filler(count: int) -> str:
    return (
        "This is long context filler data. "
        "The system stores historical information here. "
    ) * count


def build_prompt(
    position: str,
    target_tokens: int = 2048,
) -> str:
    metadata = (
        "You are testing long context retrieval. "
        "Remember the hidden code.\n"
    )

    needle = (
        f"The hidden code is {ANSWER}.\n"
    )

    filler = build_filler(200)

    if position == "beginning":
        return (
            metadata
            + needle
            + filler
            + "\nReturn only the code."
        )

    if position == "middle":
        return (
            metadata
            + filler[:len(filler)//2]
            + needle
            + filler[len(filler)//2:]
            + "\nReturn only the code."
        )

    if position == "end":
        return (
            metadata
            + filler
            + needle
            + "\nReturn only the code."
        )

    raise ValueError(
        f"unsupported position: {position}"
    )


def build_dataset():
    samples = []

    for position in [
        "beginning",
        "middle",
        "end",
    ]:
        samples.append(
            {
                "schema_version": "1.0",
                "sample_id": (
                    f"needle-{position}-2048"
                ),
                "task_type": (
                    "needle_in_a_haystack"
                ),
                "prompt": build_prompt(position),
                "system_prompt": None,
                "expectation": {
                    "reference_answer": ANSWER,
                    "required_keywords": [
                        ANSWER
                    ],
                    "required_instructions": [
                        "Return only the code."
                    ],
                },
                "information_position": position,
                "tags": [
                    "long_context",
                    "kv_cache",
                ],
                "metadata": {
                    "target_prompt_tokens": 2048,
                    "needle": ANSWER,
                },
            }
        )

    return {
        "schema_version": "1.0",
        "dataset_name": (
            "long_context_quality_v1"
        ),
        "dataset_version": "1.0",
        "description": (
            "Long context KV cache quality evaluation dataset"
        ),
        "samples": samples,
    }


def main():
    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = build_dataset()

    OUTPUT.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        f"written: {OUTPUT}"
    )


if __name__ == "__main__":
    main()