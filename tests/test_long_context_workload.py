import argparse
import builtins
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GENERATOR_PATH = (
    PROJECT_ROOT
    / "benchmark"
    / "generate_long_context_workload.py"
)


def load_generator_module():
    module_name = (
        "kvcache_long_context_workload_test_module"
    )

    spec = importlib.util.spec_from_file_location(
        module_name,
        GENERATOR_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "failed to load long-context workload generator"
        )

    module = importlib.util.module_from_spec(spec)

    sys.modules[module_name] = module

    spec.loader.exec_module(module)

    return module


generator = load_generator_module()


class FakeTokenizer:
    name_or_path = "fake-tokenizer"

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ):
        if tokenize is not False:
            raise AssertionError(
                "generator must render chat template as text"
            )

        if add_generation_prompt is not True:
            raise AssertionError(
                "generation prompt must be enabled"
            )

        if enable_thinking is not False:
            raise AssertionError(
                "thinking must be disabled"
            )

        return messages[0]["content"]

    def __call__(
        self,
        text,
        add_special_tokens=False,
    ):
        if add_special_tokens is not False:
            raise AssertionError(
                "special tokens must not be added twice"
            )

        return {
            "input_ids": text.split()
        }


def build_fake_builder():
    return generator.ExactPromptBuilder(
        FakeTokenizer(),
        model_name="fake-model",
    )


class ExactPromptBuilderTests(
    unittest.TestCase
):
    def test_builds_exact_token_prompt(
        self,
    ):
        builder = build_fake_builder()

        prompt = builder.build_prompt(
            target=80,
            index=0,
        )

        self.assertEqual(
            builder.token_count(prompt),
            80,
        )

    def test_different_samples_have_unique_prefixes(
        self,
    ):
        builder = build_fake_builder()

        first = builder.build_prompt(
            target=80,
            index=0,
        )

        second = builder.build_prompt(
            target=80,
            index=1,
        )

        first_prefix = first.splitlines()[0]
        second_prefix = second.splitlines()[0]

        self.assertNotEqual(
            first,
            second,
        )

        self.assertNotEqual(
            first_prefix,
            second_prefix,
        )

        self.assertEqual(
            len(first_prefix),
            64,
        )

        self.assertEqual(
            len(second_prefix),
            64,
        )

    def test_rejects_non_positive_target(
        self,
    ):
        builder = build_fake_builder()

        prefix = builder.build_prefix(
            target=80,
            index=0,
        )

        with self.assertRaisesRegex(
            ValueError,
            "target must be positive",
        ):
            builder.find_exact_repeat(
                prefix=prefix,
                target=0,
            )

    def test_rejects_target_smaller_than_metadata(
        self,
    ):
        builder = build_fake_builder()

        prefix = builder.build_prefix(
            target=80,
            index=0,
        )

        with self.assertRaisesRegex(
            ValueError,
            "metadata already exceeds",
        ):
            builder.find_exact_repeat(
                prefix=prefix,
                target=1,
            )

    def test_token_count_uses_input_ids(
        self,
    ):
        class MappingTokenizer(
            FakeTokenizer
        ):
            def __call__(
                self,
                text,
                add_special_tokens=False,
            ):
                return {
                    "input_ids": [
                        1,
                        2,
                        3,
                        4,
                        5,
                    ],
                    "attention_mask": [
                        1,
                        1,
                        1,
                        1,
                        1,
                    ],
                }

        builder = generator.ExactPromptBuilder(
            MappingTokenizer(),
            model_name="fake-model",
        )

        self.assertEqual(
            builder.token_count("anything"),
            5,
        )


class WorkloadSerializationTests(
    unittest.TestCase
):
    def test_writes_schema_and_metadata(
        self,
    ):
        metadata = generator.WorkloadMetadata(
            schema_version="1.0",
            name="long-context-80",
            model="fake-model",
            target_prompt_tokens=80,
            prompt_count=2,
            thinking_enabled=False,
            add_generation_prompt=True,
            filler=" data",
            suffix="\nReturn only: OK",
        )

        prompts = [
            "prompt-one",
            "prompt-two",
        ]

        with tempfile.TemporaryDirectory() as tmp:
            output_path = (
                generator.write_workload(
                    output_dir=Path(tmp),
                    metadata=metadata,
                    prompts=prompts,
                )
            )

            payload = json.loads(
                output_path.read_text(
                    encoding="utf-8",
                )
            )

        self.assertEqual(
            payload["metadata"]["schema_version"],
            "1.0",
        )

        self.assertEqual(
            payload["metadata"][
                "target_prompt_tokens"
            ],
            80,
        )

        self.assertEqual(
            payload["metadata"]["prompt_count"],
            2,
        )

        self.assertFalse(
            payload["metadata"][
                "thinking_enabled"
            ]
        )

        self.assertTrue(
            payload["metadata"][
                "add_generation_prompt"
            ]
        )

        self.assertEqual(
            payload["prompts"],
            prompts,
        )


class ArgumentValidationTests(
    unittest.TestCase
):
    def test_rejects_invalid_prompt_count(
        self,
    ):
        args = argparse.Namespace(
            prompt_count=0,
            targets=[80],
        )

        with self.assertRaisesRegex(
            ValueError,
            "prompt-count",
        ):
            generator.validate_args(args)

    def test_rejects_invalid_targets(
        self,
    ):
        args = argparse.Namespace(
            prompt_count=1,
            targets=[
                80,
                0,
                -1,
            ],
        )

        with self.assertRaisesRegex(
            ValueError,
            "targets must be positive",
        ):
            generator.validate_args(args)


class TokenizerLoadingTests(
    unittest.TestCase
):
    def test_missing_transformers_only_breaks_real_loader(
        self,
    ):
        original_import = builtins.__import__

        def import_without_transformers(
            name,
            globals=None,
            locals=None,
            fromlist=(),
            level=0,
        ):
            if name == "transformers":
                raise ModuleNotFoundError(
                    "simulated missing transformers"
                )

            return original_import(
                name,
                globals,
                locals,
                fromlist,
                level,
            )

        with patch(
            "builtins.__import__",
            side_effect=import_without_transformers,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "transformers is required",
            ):
                generator.load_tokenizer(
                    "fake-model",
                    local_files_only=True,
                )

        builder = build_fake_builder()

        prompt = builder.build_prompt(
            target=80,
            index=0,
        )

        self.assertEqual(
            builder.token_count(prompt),
            80,
        )


if __name__ == "__main__":
    unittest.main()
