"""Define the text, image and fusion architectures used in the coursework experiments."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Experiment:
    """Specify which inputs and loss each five-class comparison uses."""

    part: str
    modality: str

    method: str = "plain"

    @property
    def use_text(self):
        return self.modality in ("text", "fusion")

    @property
    def use_image(self):
        return self.modality in ("image", "fusion")


EXPERIMENTS = {
    "b-text": Experiment("B", "text"),
    "b-image": Experiment("B", "image"),
    "b-fusion-ce": Experiment("B", "fusion"),
    "b-fusion-weighted": Experiment("B", "fusion", method="class_weighted"),
}
SUITES = {"part-b": list(EXPERIMENTS)}


class TextEncoder(nn.Module):
    """Capture local phrases with 64 filters at each of two widths."""

    def __init__(self, vocabulary_size):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 128, padding_idx=0)
        self.convolutions = nn.ModuleList(
            [nn.Conv1d(128, 64, width, padding=width // 2) for width in (3, 5)]
        )

    def forward(self, tokens):
        """Return the strongest response to each filter over real tokens."""
        embeddings = self.embedding(tokens).transpose(1, 2)
        features = torch.cat([conv(embeddings).relu() for conv in self.convolutions], dim=1)
        # Padding must never win the maximum, even for a very short tweet.
        return features.masked_fill(tokens.eq(0)[:, None, :], -torch.inf).amax(dim=2)


class CrisisModel(nn.Module):
    """Apply the same 128-unit head to the chosen input or concatenated features."""

    def __init__(self, spec, vocabulary_size, classes):
        super().__init__()
        self.spec = spec
        if spec.use_text:
            self.text = TextEncoder(vocabulary_size)
        width = 128 * spec.use_text + 512 * spec.use_image
        self.hidden = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(0.2))
        self.classifier = nn.Linear(128, classes)

    def forward(self, tokens, image):
        """Keep the text vector first to match the submitted fusion checkpoint."""
        if self.spec.modality == "fusion":
            features = torch.cat((self.text(tokens), image), dim=1)
        else:
            features = self.text(tokens) if self.spec.use_text else image
        return self.classifier(self.hidden(features))
