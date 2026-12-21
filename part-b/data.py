"""Read verified splits, fit a training vocabulary and align image vectors with each pair."""

import csv
import hashlib
import re
from collections import Counter
from functools import lru_cache


import torch
from PIL import Image
from torch.utils.data import Dataset, TensorDataset

FOLDERS = {"B": "part_b_5class"}
COUNTS = {"B": (6126, 998, 955)}
SPLITS = ("train", "dev", "test")
HUMANITARIAN = (
    "affected_individuals",
    "infrastructure_and_utility_damage",
    "rescue_volunteering_or_donation_effort",
    "other_relevant_information",
    "not_humanitarian",
)
TOKEN = re.compile(r"https?://\S+|@\w+|#?\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)
WEIGHT_NAME = "resnet18-f37072fd.pth"
WEIGHT_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


@lru_cache(maxsize=None)
def read_rows(root, part, split, smoke=False):
    """Check the split size and optionally take the first four pairs per class."""
    path = root / "coursework_splits" / FOLDERS[part] / f"{split}.tsv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    expected = COUNTS[part][SPLITS.index(split)]
    if len(rows) != expected:
        raise ValueError(f"{path}: expected {expected} rows, found {len(rows)}")
    if not smoke:
        return rows
    counts = Counter()
    subset = []
    for row in rows:
        key = row["label"]
        if counts[key] < 4:
            counts[key] += 1
            subset.append(row)
    return subset


def tokenise(text):
    """Preserve punctuation and replace links and handles with shared tokens."""
    tokens = TOKEN.findall(text.lower())
    return [
        (
            "<url>"
            if token.startswith(("https://", "http://"))
            else "<user>" if token.startswith("@") and len(token) > 1 else token
        )
        for token in tokens
    ]


@lru_cache(maxsize=None)
def vocabulary(root, part, smoke):
    """Reserve indices 0 and 1 for padding and unseen words, then count training tokens."""
    counts = Counter(
        token
        for row in read_rows(root, part, "train", smoke)
        for token in tokenise(row["tweet_text"])
    )
    return {
        "<pad>": 0,
        "<unk>": 1,
        **{token: index for index, (token, _) in enumerate(counts.most_common(29998), start=2)},
    }


@lru_cache(maxsize=None)
def encoded_text(root, part, split, smoke):
    """Encode each tweet as 64 indices and give empty tweets one unknown token."""
    vocab = vocabulary(root, part, smoke)
    rows = read_rows(root, part, split, smoke)
    result = torch.zeros((len(rows), 64), dtype=torch.long)
    for index, row in enumerate(rows):
        tokens = [vocab.get(t, 1) for t in tokenise(row["tweet_text"])[:64]] or [1]
        result[index, : len(tokens)] = torch.tensor(tokens)
    return result


class ImagePaths(Dataset):
    def __init__(self, directory, paths, transform):
        self.directory = directory
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.directory / self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def cache_paths(root, smoke, mode, cache_part="B"):
    """Return unique paths for the requested task and stage without reading other splits."""
    splits = ("test",) if mode == "test" else ("train", "dev")
    return sorted(
        {row["image"] for split in splits for row in read_rows(root, cache_part, split, smoke)}
    )


class Features:
    def __init__(self, cache, expected_smoke):
        self.cache = cache
        self.smoke = expected_smoke
        self.features = None
        self.indices = None

    def for_rows(self, rows):
        if self.features is None:
            if not self.cache.is_file():
                raise FileNotFoundError(
                    f"Missing image cache {self.cache}. Run the cache command first."
                )
            saved = torch.load(self.cache, map_location="cpu", weights_only=True)
            keys, vectors = saved["paths"], saved["features"]
            if (
                saved["weight_sha256"] != WEIGHT_SHA256
                or saved["smoke"] != self.smoke
                or vectors.shape != (len(keys), 512)
                or len(set(keys)) != len(keys)
                or not torch.isfinite(vectors).all()
            ):
                raise ValueError(f"Invalid ResNet18 feature cache: {self.cache}")
            self.features = vectors
            self.indices = {path: index for index, path in enumerate(keys)}
        return self.features[[self.indices[row["image"]] for row in rows]]


def dataset(root, spec, split, smoke, features):
    """Align the selected inputs and labels in the original split order."""
    rows = read_rows(root, spec.part, split, smoke)
    empty = torch.empty((len(rows), 0))
    text = encoded_text(root, spec.part, split, smoke) if spec.use_text else empty
    images = features.for_rows(rows) if spec.use_image else empty
    targets = torch.tensor([HUMANITARIAN.index(row["label"]) for row in rows], dtype=torch.long)
    return TensorDataset(text, images, targets)


def check_weights(root):
    """Check the full digest before loading the frozen ResNet18 weights."""
    path = root / "pretrained" / WEIGHT_NAME
    if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHT_SHA256:
        raise ValueError(f"Unexpected ResNet18 weight hash: {path}")
    return path
