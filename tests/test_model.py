import json
import math
import unittest

from model import predict, train


EXAMPLES = {
    "bug_report": "export crashes frozen",
    "feature_request": "please add scheduled exports",
    "praise": "excellent helpful love",
    "usage_question": "where configure settings",
}
ROWS = [
    {"id": label, "split": "train", "label": label, "text": text}
    for label, text in EXAMPLES.items()
]


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        self.artifact = train(ROWS)

    def test_learns_category_signals(self):
        for label, message in EXAMPLES.items():
            with self.subTest(label=label):
                scores = predict(self.artifact, message.upper())
                self.assertEqual(max(scores, key=scores.get), label)
                self.assertEqual(list(scores), sorted(EXAMPLES))
                self.assertTrue(all(math.isfinite(score) and score > 0 for score in scores.values()))
                self.assertAlmostEqual(sum(scores.values()), 1)

    def test_held_out_rows_do_not_affect_artifact(self):
        test_row = dict(id="held-out", split="test", label="bug_report", text="quasar")
        self.assertEqual(train([*ROWS, test_row]), self.artifact)
        with self.assertRaisesRegex(ValueError, "known|recogniz|training"):
            predict(self.artifact, test_row["text"])

    def test_scores_survive_json_round_trip(self):
        restored = json.loads(json.dumps(self.artifact))
        self.assertEqual(predict(restored, "export crashes"), predict(self.artifact, "export crashes"))

    def test_rejects_invalid_input(self):
        for message in (None, " \n", "x" * 2001):
            with self.subTest(message=repr(message)[:30]):
                with self.assertRaises(ValueError):
                    predict(self.artifact, message)


if __name__ == "__main__":
    unittest.main()
