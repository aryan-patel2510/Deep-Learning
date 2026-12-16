"""Read verified splits, fit a training vocabulary and align image vectors with each pair."""

import csv
import hashlib
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, TensorDataset, WeightedRandomSampler

FOLDERS = {
    "A": "part_a", "B": "part_b_5class", "C1": "part_a",
    "C2": "part_c2_event_split", "C3": "part_c3_all_labels",
}
COUNTS = {
    "A": (9601, 1573, 1534), "B": (6126, 998, 955), "C1": (9601, 1573, 1534),
    "C2": (10399, 1195, 1114), "C3": (13608, 2237, 2237),
}
SPLITS = ("train", "dev", "test")
BINARY = ("not_informative", "informative")
HUMANITARIAN = (
    "affected_individuals", "infrastructure_and_utility_damage",
    "rescue_volunteering_or_donation_effort", "other_relevant_information", "not_humanitarian",
)
JOINT = ("neither", "image_only", "text_only", "both")
CONDITIONS = ("complete", "image_missing_25", "image_missing_50", "text_missing_25", "text_missing_50")
TOKEN = re.compile(r"https?://\S+|@\w+|#?\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)
WEIGHT_NAME = "resnet18-f37072fd.pth"
WEIGHT_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def labels(spec):
    if spec.part == "B":
        return HUMANITARIAN
    return JOINT if spec.joint in ("four_state", "dual", "independent") else BINARY


def target(row, spec):
    if spec.part == "C3":
        text = BINARY.index(row["label_text"])
        image = BINARY.index(row["label_image"])
        if spec.joint == "text":
            return text
        if spec.joint == "image":
            return image
        return 2 * text + image
    return labels(spec).index(row["label"])


@lru_cache(maxsize=None)
def read_rows(root, part, split, smoke=False):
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
        if part == "C3":
            key = (row["label_text"], row["label_image"])
        elif part == "C2":
            key = (row["event_name"], row["label"])
        else:
            key = row["label"]
        if counts[key] < 4:
            counts[key] += 1
            subset.append(row)
    return subset


def tokenize(text):
    tokens = TOKEN.findall(text.lower())
    return ["<url>" if token.startswith(("https://", "http://")) else "<user>"
            if token.startswith("@") and len(token) > 1 else token for token in tokens]


@lru_cache(maxsize=None)
def vocabulary(root, part, smoke):
    counts = Counter(token for row in read_rows(root, part, "train", smoke)
                     for token in tokenize(row["tweet_text"]))
    return {"<pad>": 0, "<unk>": 1, **{
        token: index for index, (token, _) in enumerate(counts.most_common(29998), start=2)
    }}


@lru_cache(maxsize=None)
def encoded_text(root, part, split, smoke):
    vocab = vocabulary(root, part, smoke)
    rows = read_rows(root, part, split, smoke)
    result = torch.zeros((len(rows), 64), dtype=torch.long)
    for index, row in enumerate(rows):
        tokens = [vocab.get(t, 1) for t in tokenize(row["tweet_text"])[:64]] or [1]
        result[index, :len(tokens)] = torch.tensor(tokens)
    return result


def availability(count, condition):
    values = torch.ones((count, 2), dtype=torch.float32)
    if condition == "train_mix":
        indices = np.random.default_rng(714).permutation(count)
        quarter = count // 4
        values[indices[:quarter], 1] = 0
        values[indices[quarter:2 * quarter], 0] = 0
    elif condition != "complete":
        modality, _, fraction = condition.split("_")
        column = int(modality == "image")
        order = np.random.default_rng(2025 + column).permutation(count)
        values[order[:count * int(fraction) // 100], column] = 0
    return values


def training_sampler(rows, method, seed):
    if method not in ("event_weighted", "shuffled_event_weights"):
        return None
    counts = Counter(row["event_name"] for row in rows)
    weights = np.array([1 / counts[row["event_name"]] for row in rows])
    if method == "shuffled_event_weights":
        weights = np.random.default_rng(seed + 500).permutation(weights)
    return WeightedRandomSampler(weights, len(rows), replacement=True,
                                 generator=torch.Generator().manual_seed(seed + 1))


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


def cache_paths(root, smoke, mode, cache_part="shared"):
    """Return unique paths for the requested task and stage without reading other splits."""
    parts = ("A", "B") if cache_part == "shared" else (cache_part,)
    splits = ("test",) if mode == "test" else ("train", "dev")
    return sorted({row["image"] for part in parts for split in splits
                   for row in read_rows(root, part, split, smoke)})


class Features:
    def __init__(self, cache, expected_smoke):
        self.cache = cache
        self.smoke = expected_smoke
        self.features = None
        self.indices = None

    def for_rows(self, rows):
        if self.features is None:
            if not self.cache.is_file():
                raise FileNotFoundError(f"Missing image cache {self.cache}. Run the cache command first.")
            saved = torch.load(self.cache, map_location="cpu", weights_only=True)
            keys, vectors = saved["paths"], saved["features"]
            if (saved["weight_sha256"] != WEIGHT_SHA256 or saved["smoke"] != self.smoke
                    or vectors.shape != (len(keys), 512) or len(set(keys)) != len(keys)
                    or not torch.isfinite(vectors).all()):
                raise ValueError(f"Invalid ResNet18 feature cache: {self.cache}")
            self.features = vectors
            self.indices = {path: index for index, path in enumerate(keys)}
        return self.features[[self.indices[row["image"]] for row in rows]]


def dataset(root, spec, split, smoke, features, condition="complete"):
    rows = read_rows(root, spec.part, split, smoke)
    empty = torch.empty((len(rows), 0))
    text = encoded_text(root, spec.part, split, smoke) if spec.use_text else empty
    images = features.for_rows(rows) if spec.use_image else empty
    targets = torch.tensor([target(row, spec) for row in rows], dtype=torch.long)
    return TensorDataset(text, images, availability(len(rows), condition), targets)


def check_weights(root):
    path = root / "pretrained" / WEIGHT_NAME
    if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHT_SHA256:
        raise ValueError(f"Unexpected ResNet18 weight hash: {path}")
    return path
