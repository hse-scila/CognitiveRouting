import csv
import sys
import unittest
from pathlib import Path
from random import Random
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluation_protocol as protocol
from prepare_evaluation_data import matched_nonhomogeneous, matched_separable
from symbolic_verification import verify_solution


class MatchedTests(unittest.TestCase):
    def test_reference_notation(self):
        equation, answer = matched_separable(Random(42))
        self.assertIn(r"\cdot", answer)
        self.assertNotIn(r"\operatorname", answer)
        self.assertEqual(verify_solution(equation, answer), "correct")

    def test_resonant_forcing(self):
        template = (r"-3y^{\prime\prime} + 5y^{\prime} + 2y ", " ch(2x)")
        equation, answer = matched_nonhomogeneous(Random(42), [template])
        self.assertEqual(equation.split("=")[1], template[1])
        self.assertEqual(verify_solution(equation, answer), "correct")

    def test_bleu_and_symbolic_can_choose_different_settings(self):
        data = protocol.input_file(protocol.ROOT, "validation")
        with data.open(encoding="utf-8-sig") as file:
            examples = list(csv.DictReader(file))
        rows = []
        for regime, alpha in protocol.VALIDATION_SETTINGS:
            for example in examples:
                rows.append(dict(example, regime=regime, alpha=alpha, evaluation_stage="validation",
                                 model_tag="qwen", token_budget=2000, run=0, dataset_sha256="hash",
                                 input_fingerprint="a" * 64, bleu_on=0.9 if alpha == 1 else 0.1,
                                 symbolic_status_on="correct" if alpha == 0 else "incorrect"))
        with patch.object(protocol, "load_workbook") as load:
            for metric, expected in [("macro_bleu", ("full", 1.0)), ("macro_accuracy", protocol.BASELINE)]:
                load.return_value.active.values = iter([list(rows[0]), *(tuple(r.values()) for r in rows)])
                with patch.object(protocol, "SELECTION_METRIC", metric):
                    self.assertEqual(protocol.read_validation(None, data, "qwen", "hash")[0], expected)
