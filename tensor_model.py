"""Run the trained Naive Bayes classifier with PyTorch tensors."""

import math

import torch

from model import LABELS, token_counts


class TensorTriage:
    def __init__(self, artifact: dict, device: str = "cuda"):
        self.artifact = artifact
        self.vocabulary = artifact["vocabulary"]
        documents = artifact["documents"]
        total_documents = sum(documents.values())
        self.log_priors = torch.tensor(
            [math.log(documents[label] / total_documents) for label in LABELS],
            dtype=torch.float64,
            device=device,
        )

        log_likelihoods = []
        for label in LABELS:
            counts = artifact["counts"][label]
            denominator = sum(counts.values()) + len(self.vocabulary)
            log_likelihoods.append([
                math.log((counts.get(word, 0) + 1) / denominator)
                for word in self.vocabulary
            ])
        self.log_likelihoods = torch.tensor(log_likelihoods, dtype=torch.float64, device=device)

    def predict(self, text: str) -> dict[str, float]:
        counts = token_counts(self.artifact, text)
        features = self.log_likelihoods.new_tensor([counts[word] for word in self.vocabulary])
        scores = (self.log_likelihoods @ features + self.log_priors).softmax(dim=0)
        return dict(zip(LABELS, scores.tolist(), strict=True))
