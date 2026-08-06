import argparse
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from evaluation.cli import (
    build_output_path,
    build_parser,
    main,
    parse_json_object,
    sanitize_file_component,
    validate_arguments,
)
from evaluation.models import (
    EvaluationDataset,
    EvaluationExpectation,
    EvaluationSample,
    EvaluationTaskType,
    InformationPosition,
)


def build_arguments(
    **overrides,
) -> argparse.Namespace:
    values = {
        "max_tokens": 32,
        "repeat": 1,
        "timeout_seconds": 120.0,
        "pass_threshold": 1.0,
        "kv_policy_config": "{}",
    }
    values.update(overrides)

    return argparse.Namespace(**values)


def build_dataset() -> EvaluationDataset:
    return EvaluationDataset(
        dataset_name="needle-smoke",
        dataset_version="1.0",
        samples=[
            EvaluationSample(
                sample_id="needle-001",
                task_type=(
                    EvaluationTaskType
                    .NEEDLE_IN_A_HAYSTACK
                ),
                prompt=(
                    "The access code is BLUE-731. "
                    "What is the access code?"
                ),
                expectation=EvaluationExpectation(
                    reference_answer="BLUE-731",
                    required_keywords=[
                        "BLUE-731"
                    ],
                ),
                information_position=(
                    InformationPosition.BEGINNING
                ),
            )
        ],
    )


class ParseJsonObjectTests(unittest.TestCase):
    def test_accepts_json_object(
        self,
    ) -> None:
        parsed = parse_json_object(
            '{"window_size": 16}'
        )

        self.assertEqual(
            parsed,
            {"window_size": 16},
        )

    def test_rejects_invalid_json(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "must be valid JSON",
        ):
            parse_json_object(
                '{"window_size":'
            )

    def test_rejects_non_object_json(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "must be a JSON object",
        ):
            parse_json_object(
                "[16]"
            )


class FilenameTests(unittest.TestCase):
    def test_sanitizes_filename_component(
        self,
    ) -> None:
        sanitized = sanitize_file_component(
            "Needle Smoke / V1"
        )

        self.assertEqual(
            sanitized,
            "Needle_Smoke_V1",
        )

    def test_uses_fallback_for_empty_component(
        self,
    ) -> None:
        sanitized = sanitize_file_component(
            "///"
        )

        self.assertEqual(
            sanitized,
            "evaluation",
        )

    def test_builds_versioned_output_path(
        self,
    ) -> None:
        path = build_output_path(
            "evaluation/results",
            dataset_name="needle-smoke",
            kv_policy="sliding window",
            run_id="run-001",
        )

        self.assertEqual(
            path,
            Path(
                "evaluation/results/"
                "needle-smoke_"
                "sliding_window_"
                "run-001.json"
            ),
        )


class ParserTests(unittest.TestCase):
    def test_parser_applies_defaults(
        self,
    ) -> None:
        parser = build_parser()

        args = parser.parse_args(
            [
                "--dataset",
                "dataset.json",
            ]
        )

        self.assertEqual(
            args.base_url,
            "http://127.0.0.1:18000",
        )
        self.assertEqual(
            args.model,
            "local-llm",
        )
        self.assertEqual(
            args.kv_policy,
            "full",
        )
        self.assertEqual(
            args.repeat,
            1,
        )
        self.assertEqual(
            args.pass_threshold,
            1.0,
        )


class ArgumentValidationTests(unittest.TestCase):
    def assert_validation_error(
        self,
        expected_message: str,
        **overrides,
    ) -> None:
        parser = Mock()
        parser.error.side_effect = ValueError(
            expected_message
        )

        with self.assertRaisesRegex(
            ValueError,
            expected_message,
        ):
            validate_arguments(
                parser,
                build_arguments(
                    **overrides
                ),
            )

        parser.error.assert_called_once()

    def test_rejects_non_positive_max_tokens(
        self,
    ) -> None:
        self.assert_validation_error(
            "max-tokens must be positive",
            max_tokens=0,
        )

    def test_rejects_non_positive_repeat(
        self,
    ) -> None:
        self.assert_validation_error(
            "repeat must be positive",
            repeat=0,
        )

    def test_rejects_non_positive_timeout(
        self,
    ) -> None:
        self.assert_validation_error(
            "timeout-seconds must be positive",
            timeout_seconds=0,
        )

    def test_rejects_invalid_pass_threshold(
        self,
    ) -> None:
        self.assert_validation_error(
            "pass-threshold must be between 0 and 1",
            pass_threshold=1.1,
        )

    def test_rejects_invalid_policy_config(
        self,
    ) -> None:
        self.assert_validation_error(
            "kv-policy-config must be valid JSON",
            kv_policy_config="{invalid",
        )

    def test_returns_valid_policy_config(
        self,
    ) -> None:
        parser = Mock()

        config = validate_arguments(
            parser,
            build_arguments(
                kv_policy_config=(
                    '{"window_size": 16}'
                )
            ),
        )

        self.assertEqual(
            config,
            {"window_size": 16},
        )
        parser.error.assert_not_called()


class MainTests(unittest.TestCase):
    @patch(
        "evaluation.cli.save_run_output"
    )
    @patch(
        "evaluation.cli.run_evaluation"
    )
    @patch(
        "evaluation.cli.make_http_sender"
    )
    @patch(
        "evaluation.cli.load_dataset"
    )
    def test_main_wires_dataset_run_and_output(
        self,
        load_dataset: Mock,
        make_http_sender: Mock,
        run_evaluation: Mock,
        save_run_output: Mock,
    ) -> None:
        dataset = build_dataset()
        load_dataset.return_value = dataset

        sender = Mock()
        make_http_sender.return_value = sender

        summary = Mock()
        summary.model_dump_json.return_value = (
            '{"sample_count": 1}'
        )

        quality = SimpleNamespace(
            overall_score=1.0,
            passed=True,
        )

        result = SimpleNamespace(
            success=True,
            quality=quality,
            sample_id="needle-001",
            error=None,
        )

        output = SimpleNamespace(
            summary=summary,
            results=[result],
        )

        run_evaluation.return_value = output

        arguments = [
            "evaluation.cli",
            "--dataset",
            (
                "evaluation/datasets/"
                "needle_smoke_v1.json"
            ),
            "--base-url",
            "http://localhost:18001",
            "--model",
            "local-llm",
            "--max-tokens",
            "16",
            "--kv-policy",
            "sliding_window",
            "--kv-policy-config",
            '{"window_size": 16}',
            "--repeat",
            "2",
            "--run-id",
            "cli-test-run",
            "--output-dir",
            "/tmp/evaluation-results",
        ]

        with patch(
            "sys.argv",
            arguments,
        ):
            main()

        load_dataset.assert_called_once_with(
            (
                "evaluation/datasets/"
                "needle_smoke_v1.json"
            )
        )

        make_http_sender.assert_called_once_with(
            "http://localhost:18001",
            timeout_seconds=120.0,
        )

        run_evaluation.assert_called_once()

        call = run_evaluation.call_args
        called_dataset = call.args[0]
        called_run = call.args[1]
        called_sender = call.args[2]

        self.assertIs(
            called_dataset,
            dataset,
        )
        self.assertIs(
            called_sender,
            sender,
        )
        self.assertEqual(
            called_run.run_id,
            "cli-test-run",
        )
        self.assertEqual(
            called_run.max_tokens,
            16,
        )
        self.assertEqual(
            called_run.repeat,
            2,
        )
        self.assertEqual(
            called_run.kv_policy,
            "sliding_window",
        )
        self.assertEqual(
            called_run.kv_policy_config,
            {"window_size": 16},
        )

        save_run_output.assert_called_once_with(
            Path(
                "/tmp/evaluation-results/"
                "needle-smoke_"
                "sliding_window_"
                "cli-test-run.json"
            ),
            output,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)