"""Define the text, image and fusion architectures used in the coursework experiments."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


@dataclass(frozen=True)
class Experiment:
    part: str
    modality: str
    encoder: str = "cnn"
    method: str = "plain"
    joint: str = "standard"

    @property
    def use_text(self):
        return self.modality in ("text", "fusion")

    @property
    def use_image(self):
        return self.modality in ("image", "fusion")


EXPERIMENTS = {
    "a-majority": Experiment("A", "majority"),
    "a-text": Experiment("A", "text"),
    "a-image": Experiment("A", "image"),
    "a-fusion-cnn": Experiment("A", "fusion"),
    "a-fusion-bilstm": Experiment("A", "fusion", "bilstm"),
    "b-text": Experiment("B", "text"),
    "b-image": Experiment("B", "image"),
    "b-fusion-ce": Experiment("B", "fusion"),
    "b-fusion-weighted": Experiment("B", "fusion", method="class_weighted"),
    "c1-simple": Experiment("C1", "fusion"),
    "c1-gated": Experiment("C1", "fusion", method="learned_gate"),
    "c1-gate-ablation": Experiment("C1", "fusion", method="fixed_gate"),
    "c2-text": Experiment("C2", "text"),
    "c2-image": Experiment("C2", "image"),
    "c2-fusion": Experiment("C2", "fusion"),
    "c2-event-balanced": Experiment("C2", "fusion", method="event_weighted"),
    "c2-event-ablation": Experiment("C2", "fusion", method="shuffled_event_weights"),
    "c3-text": Experiment("C3", "text", joint="text"),
    "c3-image": Experiment("C3", "image", joint="image"),
    "c3-independent": Experiment("C3", "independent", joint="independent"),
    "c3-four-state": Experiment("C3", "fusion", joint="four_state"),
    "c3-dual-head": Experiment("C3", "fusion", joint="dual"),
    "c3-dual-ablation": Experiment("C3", "fusion", method="no_image", joint="dual"),
}
SUITES = {
    f"part-{part.lower()}": [name for name, spec in EXPERIMENTS.items() if spec.part == part]
    for part in ("A", "B", "C1")
}


class TextEncoder(nn.Module):
    def __init__(self, vocabulary_size, kind):
        super().__init__()
        self.kind = kind
        self.embedding = nn.Embedding(vocabulary_size, 128, padding_idx=0)
        if kind == "cnn":
            self.convolutions = nn.ModuleList(
                [nn.Conv1d(128, 64, width, padding=width // 2) for width in (3, 5)]
            )
        else:
            self.lstm = nn.LSTM(128, 64, batch_first=True, bidirectional=True)

    def forward(self, tokens):
        embeddings = self.embedding(tokens)
        present = tokens.ne(0)
        if self.kind == "cnn":
            features = [conv(embeddings.transpose(1, 2)).relu() for conv in self.convolutions]
            return torch.cat(features, dim=1).masked_fill(~present[:, None, :], -torch.inf).amax(dim=2)
        packed = pack_padded_sequence(embeddings, present.sum(1).cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return torch.cat((hidden[0], hidden[1]), dim=1)


class CrisisModel(nn.Module):
    """Apply the same 128-unit head to the chosen input or concatenated features."""

    def __init__(self, spec, vocabulary_size, classes):
        super().__init__()
        self.spec = spec
        if spec.use_text:
            self.text = TextEncoder(vocabulary_size, spec.encoder)
        width = 128 * spec.use_text + 512 * spec.use_image
        if spec.part == "C1":
            width += 2
        if spec.method == "learned_gate":
            self.gate = nn.Linear(width, 1)
        self.hidden = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(0.2))
        self.classifier = nn.Linear(128, 4 if spec.joint == "dual" else classes)

    def forward(self, tokens, image, available):
        spec = self.spec
        if spec.use_text:
            text = self.text(tokens)
        if spec.method == "no_image":
            image = torch.zeros_like(image)
        if spec.part == "C1":
            text = text * available[:, 0:1]
            image = image * available[:, 1:2]
            if spec.method in ("learned_gate", "fixed_gate"):
                if spec.method == "learned_gate":
                    logit = self.gate(torch.cat((text, image, available), dim=1))
                    weights = torch.sigmoid(torch.cat((logit, -logit), dim=1))
                    both = available.prod(dim=1, keepdim=True).bool()
                    weights = torch.where(both, weights, available)
                else:
                    weights = available / available.sum(1, keepdim=True)
                text = text * weights[:, 0:1]
                image = image * weights[:, 1:2]
            features = torch.cat((text, image, available), dim=1)
        elif spec.modality == "fusion":
            features = torch.cat((text, image), dim=1)
        else:
            features = text if spec.use_text else image
        return self.classifier(self.hidden(features))


def binary_head_probabilities(logits):
    probabilities = logits.reshape(-1, 2, 2).softmax(dim=2)
    return probabilities[:, 0], probabilities[:, 1]


def independent_probabilities(text, image):
    # Joint states are indexed as 2 * text_label + image_label.
    return (text[:, :, None] * image[:, None, :]).reshape(-1, 4)
