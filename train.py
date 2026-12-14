"""Train on the frozen synthetic corpus and report held-out predictions."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from model import LABELS, predict, train


ROOT = Path(__file__).resolve().parent


def write_json(path: Path, value: object) -> bytes:
    content = (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(content)
    return content


def main() -> None:
    dataset = (ROOT / "data" / "messages.json").read_bytes()
    rows = json.loads(dataset)
    split_counts = {
        split: dict(Counter(row["label"] for row in rows if row["split"] == split))
        for split in ("train", "test")
    }
    test_rows = [row for row in rows if row["split"] == "test"]
    if not test_rows:
        raise ValueError("Evaluation requires held-out examples.")

    artifact = train(rows)
    predictions = []
    for row in test_rows:
        try:
            scores = predict(artifact, row["text"])
        except ValueError:
            scores = {}
        choice = max(scores, key=scores.get) if scores else "abstain"
        predictions.append({
            "id": row["id"],
            "text": row["text"],
            "expected": row["label"],
            "predicted": choice,
            "scores": scores,
        })

    outcomes = (*LABELS, "abstain") if any(not row["scores"] for row in predictions) else LABELS
    confusion = {label: dict.fromkeys(outcomes, 0) for label in LABELS}
    for row in predictions:
        confusion[row["expected"]][row["predicted"]] += 1
    correct = sum(confusion[label][label] for label in LABELS)
    f1 = {}
    for label in LABELS:
        actual = sum(confusion[label].values())
        predicted = sum(confusion[other][label] for other in LABELS)
        f1[label] = 2 * confusion[label][label] / (actual + predicted) if actual + predicted else 0

    results = ROOT / "artifacts"
    results.mkdir(exist_ok=True)
    model_bytes = write_json(results / "model.json", artifact)
    metrics = {
        "accuracy": correct / len(test_rows),
        "correct": correct,
        "macro_f1": sum(f1.values()) / len(LABELS),
        "per_class_f1": f1,
        "split_counts": split_counts,
        "confusion_matrix": confusion,
        "dataset_sha256": hashlib.sha256(dataset).hexdigest(),
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
    }
    write_json(results / "predictions.json", predictions)
    write_json(results / "metrics.json", metrics)
    print(f"Held-out accuracy: {correct}/{len(test_rows)} ({metrics['accuracy']:.1%})")
    print(f"Held-out macro-F1: {metrics['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
