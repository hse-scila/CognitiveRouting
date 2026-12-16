import sys
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from steering_io import (
    encode_answer_supervision, original_answer, read_generation, reasoning_column, sanitize_reasoning,
)
from symbolic_verification import SymbolicVerifier, verify_solution


class TestTokenizer:
    eos_token_id = 0

    def encode(self, text, *, add_special_tokens):
        return list(text.encode())

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces=False):
        self.decoded_ids = ids
        return bytes(token for token in ids if token != self.eos_token_id).decode()


class TrainingTests(unittest.TestCase):
    def test_aliases_and_answer_removal(self):
        for column in ("reasoning", "solution_latex", "llm_solution"):
            self.assertEqual(reasoning_column(["equation", column]), column)
        with self.assertRaises(ValueError):
            reasoning_column(["equation", "true_answer"])
        trace = (
            r"Integrate term by term. \[y(x)=\int 4x^3\,dx\]"
            r"\[y(x)=x^4+A\] The formula also appears as \(x^{4}+C\)."
            "\nPlain repeat y = x^4 + constant.\n"
            r"\boxed{y=\frac{4x^4}{4}+C}"
            "\n**Final answer**\nThe completed result."
        )
        cleaned = sanitize_reasoning(trace, r"y=x^4+C")
        self.assertIn(r"\int 4x^3", cleaned)
        self.assertNotIn("x^4", cleaned)
        self.assertNotIn(r"x^{4}", cleaned)
        self.assertNotIn("completed result", cleaned)
        self.assertNotIn(r"\boxed", cleaned)

    def test_mask_includes_only_answer_and_eos(self):
        ids, labels = encode_answer_supervision(TestTokenizer(), "Hint", "Answer", 11)
        self.assertEqual(ids, list(b"HintAnswer") + [0])
        self.assertEqual(labels, [-100] * 4 + list(b"Answer") + [0])
        with self.assertRaises(ValueError):
            encode_answer_supervision(TestTokenizer(), "Hint", "Answer", 10)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = TestTokenizer()
        self.prompt = list(br"Write \boxed{y=...+C}")

    def read(self, completion, limit, eos_token_id=(0, 255)):
        return read_generation(self.prompt + list(completion), len(self.prompt),
                               self.tokenizer, limit, eos_token_id)

    def test_prompt_box_is_never_an_answer(self):
        result = self.read(b"No answer\x00", 10)
        self.assertEqual(result.answer, "")
        self.assertEqual(result.text, "No answer")
        self.assertEqual(result.answer_status, "missing_box")
        self.assertEqual(result.stop_reason, "eos")
        self.assertEqual(result.token_count, 10)

    def test_original_full_sequence_and_audit_text(self):
        result = read_generation(self.prompt + list(b"No answer\x00"), len(self.prompt),
                                 self.tokenizer, 10, 0, original_io=True)
        self.assertEqual((result.answer, result.answer_status), ("y=...+C", "prompt_box"))
        self.assertEqual((result.text, result.token_count, result.stop_reason), ("No answer", 10, "eos"))

    def test_original_literal_marker_and_brace_counting(self):
        prompt = r"Write \boxed{y=...+C}"
        for text, expected in (
            (r"\boxed {x+C}", ("y=...+C", "prompt_box")),
            (r"\boxed{\frac{x}{2}+C}", (r"\frac{x}{2}+C", "boxed")),
            (r"\boxed{x+C} \boxed{y=", ("", "incomplete_box")),
            (r"\boxed{}", ("", "empty_box")),
            (r"\boxed{x\} more", ("x\\", "boxed")),
        ):
            with self.subTest(text=text):
                self.assertEqual(original_answer(prompt + text, text), expected)

    def test_nested_and_truncated_boxes(self):
        completion = br"\boxed{y=\frac{x^{2}}{2}+K}"
        result = self.read(completion + b"\x00\x00", len(completion) + 1)
        self.assertEqual(result.answer, r"y=\frac{x^{2}}{2}+K")
        self.assertEqual(result.token_count, len(completion) + 1)
        self.assertEqual(result.stop_reason, "eos")
        truncated = br"\boxed{x+C} \boxed{y=\frac{x"
        result = self.read(truncated, len(truncated))
        self.assertEqual(result.answer, "")
        self.assertEqual(result.answer_status, "incomplete_box")
        self.assertEqual(result.stop_reason, "max_new_tokens")


class SymbolicTests(unittest.TestCase):
    def test_equivalent_families_for_all_classes(self):
        cases = [
            (r"y^{\prime}=2x", r"y=K+x^2"),
            (r"y^{\prime}=\frac{1}{x}", r"y=A+\ln\left|x\right|"),
            (r"y^{\prime}=\frac{d}{d x}\operatorname{ctan}{\left(x \right)}", r"y=\ctg(x)+K"),
            (r"y'=\cos{\left(x\right)} \frac{d}{d x}\operatorname{ctan}{\left(x \right)}"
             r"-\sin(x)\cot(x)", r"y=\cos(x)\cot(x)+K"),
            (r"y^{\prime}=2xy", r"y=K e^{x^2}"),
            (r"-y^{\prime\prime}+4y^{\prime}+3y=\cos(x)",
             r"y=A e^{x(2+\sqrt{7})}+B e^{x(2-\sqrt{7})}+\frac{\sin(x)+\cos(x)}{8}"),
        ]
        with SymbolicVerifier() as verifier:
            for equation, answer in cases:
                with self.subTest(equation=equation, answer=answer):
                    self.assertEqual(verifier.verify(equation, answer), "correct")

    def test_wrong_incomplete_and_unparseable(self):
        self.assertEqual(verify_solution("y'=2x", "y=x+K"), "incorrect")
        self.assertEqual(verify_solution("y'=2x", "y=x^2"), "incorrect")
        self.assertEqual(verify_solution("y''+y=0", r"y=A\sin(x)+B\sin(x)"), "incorrect")
        self.assertEqual(verify_solution("y'=2x", "y=x^2+K+"), "answer_parse_error")
        self.assertEqual(verify_solution("y'=2x", "y=...+C"), "answer_parse_error")
        self.assertEqual(verify_solution("unparseable", "y=x^2+K"), "equation_parse_error")
        self.assertEqual(verify_solution("y'=2x", ""), "no_answer")

    def test_worker_restarts_after_timeout(self):
        with SymbolicVerifier(timeout_seconds=0.01) as verifier:
            verifier._start()
            with patch.object(verifier._reader, "submit", return_value=Future()):
                self.assertEqual(verifier.verify("y'=2x", "y=x^2+K"), "timeout")
            verifier.timeout_seconds = 5
            self.assertEqual(verifier.verify("y'=2x", "y=x^2+K"), "correct")


if __name__ == "__main__":
    unittest.main()
