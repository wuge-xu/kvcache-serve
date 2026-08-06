import unittest

from evaluation.models import EvaluationExpectation
from evaluation.scoring import (
    contains_text,
    is_json_output,
    is_list_output,
    is_markdown_table,
    normalize_text,
    score_expected_format,
    score_text_response,
)


class TextNormalizationTests(unittest.TestCase):
    def test_normalizes_whitespace_and_case(
        self,
    ) -> None:
        normalized = normalize_text(
            "  Blue-\n731  ",
            case_sensitive=False,
        )

        self.assertEqual(normalized, "blue- 731")

    def test_preserves_case_when_requested(
        self,
    ) -> None:
        normalized = normalize_text(
            " BLUE-731 ",
            case_sensitive=True,
        )

        self.assertEqual(normalized, "BLUE-731")

    def test_contains_text_is_case_insensitive_by_default(
        self,
    ) -> None:
        self.assertTrue(
            contains_text(
                "The code is blue-731.",
                "BLUE-731",
                case_sensitive=False,
            )
        )


class OutputFormatTests(unittest.TestCase):
    def test_accepts_valid_json(
        self,
    ) -> None:
        self.assertTrue(
            is_json_output('{"code": "BLUE-731"}')
        )

    def test_rejects_invalid_json(
        self,
    ) -> None:
        self.assertFalse(
            is_json_output('{"code": }')
        )

    def test_accepts_markdown_list(
        self,
    ) -> None:
        answer = "- first\n- second\n- third"

        self.assertTrue(
            is_list_output(answer)
        )

    def test_rejects_plain_text_as_list(
        self,
    ) -> None:
        self.assertFalse(
            is_list_output(
                "first\nsecond\nthird"
            )
        )

    def test_accepts_markdown_table(
        self,
    ) -> None:
        answer = (
            "| Name | Value |\n"
            "|---|---|\n"
            "| Code | BLUE-731 |"
        )

        self.assertTrue(
            is_markdown_table(answer)
        )

    def test_rejects_unsupported_format(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "unsupported expected format",
        ):
            score_expected_format(
                "xml",
                "<code>BLUE-731</code>",
            )


class DeterministicScoringTests(unittest.TestCase):
    def test_full_match_passes(
        self,
    ) -> None:
        expectation = EvaluationExpectation(
            reference_answer="BLUE-731",
            required_keywords=["BLUE-731"],
            forbidden_keywords=["UNKNOWN"],
        )

        score = score_text_response(
            expectation,
            "BLUE-731",
        )

        self.assertEqual(score.exact_match, 1.0)
        self.assertEqual(score.keyword_recall, 1.0)
        self.assertEqual(score.overall_score, 1.0)
        self.assertTrue(score.passed)
        self.assertEqual(score.failure_reasons, [])

    def test_case_insensitive_match_passes(
        self,
    ) -> None:
        expectation = EvaluationExpectation(
            reference_answer="BLUE-731",
        )

        score = score_text_response(
            expectation,
            "blue-731",
        )

        self.assertEqual(score.exact_match, 1.0)
        self.assertTrue(score.passed)

    def test_case_sensitive_mismatch_fails(
        self,
    ) -> None:
        expectation = EvaluationExpectation(
            reference_answer="BLUE-731",
            case_sensitive=True,
        )

        score = score_text_response(
            expectation,
            "blue-731",
        )

        self.assertEqual(score.exact_match, 0.0)
        self.assertFalse(score.passed)
        self.assertIn(
            "answer does not exactly match reference",
            score.failure_reasons,
        )

    def test_partial_keyword_recall(
        self,
    ) -> None:
        expectation = EvaluationExpectation(
            required_keywords=[
                "BLUE-731",
                "北京",
            ],
        )

        score = score_text_response(
            expectation,
            "验证码是 BLUE-731。",
            pass_threshold=0.5,
        )

        self.assertEqual(score.keyword_recall, 0.5)
        self.assertEqual(
            score.matched_keywords,
            ["BLUE-731"],
        )
        self.assertEqual(
            score.missing_keywords,
            ["北京"],
        )
        self.assertTrue(score.passed)

    def test_forbidden_keyword_forces_failure(
        self,
    ) -> None:
        expectation = EvaluationExpectation(
            required_keywords=["BLUE-731"],
            forbidden_keywords=["SECRET"],
        )

        score = score_text_response(
            expectation,
            "BLUE-731 SECRET",
            pass_threshold=0.5,
        )

        self.assertFalse(score.passed)
        self.assertEqual(
            score.forbidden_keywords_found,
            ["SECRET"],
        )
        self.assertIn(
            "forbidden keywords found: SECRET",
            score.failure_reasons,
        )

    def test_instruction_results_are_scored(
        self,
    ) -> None:
        expectation = EvaluationExpectation(
            required_instructions=[
                "使用中文回答",
                "只输出一行",
            ],
        )

        score = score_text_response(
            expectation,
            "验证码是 BLUE-731",
            instruction_results={
                "使用中文回答": True,
                "只输出一行": False,
            },
            pass_threshold=0.5,
        )

        self.assertEqual(
            score.instruction_following_rate,
            0.5,
        )
        self.assertEqual(
            score.satisfied_instructions,
            ["使用中文回答"],
        )
        self.assertEqual(
            score.failed_instructions,
            ["只输出一行"],
        )
        self.assertTrue(score.passed)

    def test_missing_instruction_results_raise_error(
        self,
    ) -> None:
        expectation = EvaluationExpectation(
            required_instructions=[
                "使用中文回答",
            ],
        )

        with self.assertRaisesRegex(
            ValueError,
            "instruction_results are required",
        ):
            score_text_response(
                expectation,
                "验证码是 BLUE-731",
            )

    def test_missing_one_instruction_judgment_raises_error(
        self,
    ) -> None:
        expectation = EvaluationExpectation(
            required_instructions=[
                "使用中文回答",
                "只输出一行",
            ],
        )

        with self.assertRaisesRegex(
            ValueError,
            "missing instruction judgments",
        ):
            score_text_response(
                expectation,
                "验证码是 BLUE-731",
                instruction_results={
                    "使用中文回答": True,
                },
            )

    def test_json_format_failure_is_explained(
        self,
    ) -> None:
        expectation = EvaluationExpectation(
            expected_format="json",
        )

        score = score_text_response(
            expectation,
            "not-json",
        )

        self.assertEqual(score.format_correct, 0.0)
        self.assertFalse(score.passed)
        self.assertIn(
            "answer does not match expected format: json",
            score.failure_reasons,
        )

    def test_multiple_scores_are_averaged(
        self,
    ) -> None:
        expectation = EvaluationExpectation(
            reference_answer="BLUE-731",
            required_keywords=[
                "BLUE-731",
                "北京",
            ],
        )

        score = score_text_response(
            expectation,
            "BLUE-731",
            pass_threshold=0.7,
        )

        self.assertEqual(score.exact_match, 1.0)
        self.assertEqual(score.keyword_recall, 0.5)
        self.assertEqual(score.overall_score, 0.75)
        self.assertTrue(score.passed)

    def test_invalid_pass_threshold_is_rejected(
        self,
    ) -> None:
        expectation = EvaluationExpectation(
            reference_answer="BLUE-731",
        )

        with self.assertRaisesRegex(
            ValueError,
            "pass_threshold must be between 0 and 1",
        ):
            score_text_response(
                expectation,
                "BLUE-731",
                pass_threshold=1.1,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)