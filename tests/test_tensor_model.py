import json
import unittest
from importlib.util import find_spec
from pathlib import Path

from model import predict, train


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(find_spec("torch"), "PyTorch is needed for tensor parity checks")
class TensorClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tensor_model import TensorTriage

        cls.rows = json.loads((ROOT / "data" / "messages.json").read_bytes())
        cls.artifact = train(cls.rows)
        cls.classifier = TensorTriage(cls.artifact, device="cpu")

    def test_cpu_tensors_match_held_out_scores(self):
        for row in self.rows:
            if row["split"] != "test":
                continue
            with self.subTest(id=row["id"]):
                try:
                    expected = predict(self.artifact, row["text"])
                except ValueError as error:
                    with self.assertRaises(ValueError) as raised:
                        self.classifier.predict(row["text"])
                    self.assertEqual(str(raised.exception), str(error))
                    continue
                actual = self.classifier.predict(row["text"])
                self.assertEqual(list(actual), list(expected))
                for label in expected:
                    self.assertAlmostEqual(actual[label], expected[label], places=12)

    def test_cpu_tensors_match_input_validation(self):
        for message in (None, " \n", "x" * 2001, "zzzzxy"):
            with self.subTest(message=repr(message)[:30]):
                with self.assertRaises(ValueError) as baseline:
                    predict(self.artifact, message)
                with self.assertRaises(ValueError) as raised:
                    self.classifier.predict(message)
                self.assertEqual(str(raised.exception), str(baseline.exception))
