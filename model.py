"""Train and run a multinomial Naive Bayes classifier."""

import math
import re
from collections import Counter


LABELS = ("bug_report", "feature_request", "praise", "usage_question")
WORDS = re.compile(r"[a-z]+(?:'[a-z]+)?")


def train(rows: list[dict]) -> dict:
    documents = dict.fromkeys(LABELS, 0)
    counts = {label: Counter() for label in LABELS}
    for row in rows:
        if row["split"] != "train":
            continue
        label = row["label"]
        documents[label] += 1
        counts[label].update(WORDS.findall(row["text"].lower()))

    if not all(documents.values()):
        raise ValueError("Training requires examples for all four categories.")
    vocabulary = sorted({word for words in counts.values() for word in words})
    if not vocabulary:
        raise ValueError("Training requires text with recognizable English words.")

    return {
        "documents": documents,
        "counts": {label: dict(words) for label, words in counts.items()},
        "vocabulary": vocabulary,
    }


def token_counts(artifact: dict, text: str) -> Counter:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a support message to classify.")
    if len(text) > 2000:
        raise ValueError("Use 2,000 characters or fewer.")

    vocabulary = set(artifact["vocabulary"])
    tokens = Counter(word for word in WORDS.findall(text.lower()) if word in vocabulary)
    if not tokens:
        raise ValueError("No words from the training set were recognized. Try a more descriptive message.")
    return tokens


def predict(artifact: dict, text: str) -> dict[str, float]:
    tokens = token_counts(artifact, text)
    documents = artifact["documents"]
    total_documents = sum(documents.values())
    log_scores = {}
    for label in LABELS:
        word_counts = artifact["counts"][label]
        denominator = sum(word_counts.values()) + len(artifact["vocabulary"])
        log_likelihood = sum(
            count * math.log((word_counts.get(word, 0) + 1) / denominator)
            for word, count in tokens.items()
        )
        log_scores[label] = math.log(documents[label] / total_documents) + log_likelihood

    highest = max(log_scores.values())
    weights = {label: math.exp(score - highest) for label, score in log_scores.items()}
    total_weight = sum(weights.values())
    return {label: weight / total_weight for label, weight in weights.items()}
