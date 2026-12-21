"""Rebuild diagnostics.json from saved results, splits and image checksums.

Run with python3 check_evidence.py. No training, image files
or third-party packages are needed. Rates are fractions, not percentages.
"""

import csv
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets"
LABELS = ("not_informative", "informative")
SEEDS = ("0", "1", "2")


def read_rows(path):
    """Keep tweet and image identifiers as strings."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t" if path.suffix == ".tsv" else ","))


def tokenise(text):
    """Match the notebooks' tokenisation before the 64-token limit."""
    text = re.sub(r"\bRT\b", " ", html.unescape(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text, flags=re.IGNORECASE)
    text = re.sub(r"@\w+", " <user> ", text)
    return re.findall(r"<url>|<user>|[a-z0-9]+|[!?]", text.replace("#", " "))


def text_coverage(splits, expected_size):
    """Count token occurrences per pair after truncation, excluding padding."""
    # As in the notebooks, fit on full training tweets before shortening them.
    counts = Counter(t for row in splits["train"] for t in tokenise(row["tweet_text"]))
    vocab = {t for t, n in counts.items() if n >= 2} | {"<pad>", "<unk>"}
    assert len(vocab) == expected_size, "Training vocabulary differs from the notebook"
    coverage = {"vocabulary_size": len(vocab)}
    for name, rows in splits.items():
        tokens = Counter(t for row in rows for t in tokenise(row["tweet_text"])[:64])
        unknown = Counter({t: n for t, n in tokens.items() if t not in vocab})
        missing = unknown.total()
        coverage[name] = {
            "pairs": len(rows),
            "distinct_tweets": len({row["tweet_id"] for row in rows}),
            "non_padding_tokens": tokens.total(),
            "unknown_tokens": missing,
            "unknown_rate": round(missing / tokens.total(), 8),
        }
        if name == "test" and unknown:
            token, count = unknown.most_common(1)[0]
            coverage[name]["most_frequent_unknown"] = {"token": token, "count": count}
    return coverage


def class_f1(rows):
    """Return the F1 of each class for one seed, counting every test pair."""
    counts = Counter((row["label"], row["prediction"]) for row in rows)
    errors = sum(n for (actual, predicted), n in counts.items() if actual != predicted)
    scores = {}
    for label in LABELS:
        twice_correct = 2 * counts[label, label]
        denominator = twice_correct + errors
        scores[label] = twice_correct / denominator if denominator else 0.0
    return scores


def repeated_images(splits):
    """Find test rows whose file bytes occur in training or validation."""
    # The saved SHA-256 manifest covers images even when the archive is absent.
    hashes = {}
    for line in (DATA / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, path = line.split("  ", 1)
        hashes[path.removeprefix("CrisisMMD_v2.0/")] = digest
    earlier = {hashes[r["image"]] for s in ("train", "dev") for r in splits[s]}
    return {r["image_id"] for r in splits["test"] if hashes[r["image"]] in earlier}


def fusion_cases(predictions, runs):
    """Compare TextCNN fusion with both unimodal predictions on the same pairs."""
    medians, correct = {}, {}
    for model in ("text_cnn", "image_only", "fusion_text_cnn"):
        scores = [
            (float(r["validation_macro_f1"]), r["seed"]) for r in runs if r["model"] == model
        ]
        seed = sorted(scores)[1][1]
        medians[model] = int(seed)
        correct[model] = {
            r["image_id"] for r in predictions[model, seed] if r["label"] == r["prediction"]
        }
    text, image, fusion = correct["text_cnn"], correct["image_only"], correct["fusion_text_cnn"]
    return {
        "median_validation_seeds": medians,
        # A binary disagreement means exactly one of the two inputs was right.
        "single_models_disagree": len(text ^ image),
        "fusion_correct_when_singles_disagree": len(fusion & (text ^ image)),
        "image_alone_correct": len(image - text),
        "text_alone_correct": len(text - image),
        "fusion_keeps_image_correct": len(fusion & (image - text)),
        "fusion_keeps_text_correct": len(fusion & (text - image)),
        "fusion_correct_both_unimodal_wrong": len(fusion - (text | image)),
        "fusion_wrong_both_unimodal_correct": len((text & image) - fusion),
    }


def event_mix(train, sampled):
    """Separate expected class proportions from observed event draw shares."""
    sizes = Counter(r["event_name"] for r in train)
    positives = Counter(r["event_name"] for r in train if r["label"] == "informative")
    rates = {event: positives[event] / sizes[event] for event in sorted(sizes)}
    result = {
        "informative_by_event": {k: round(v, 8) for k, v in rates.items()},
        "uniform_informative_rate": round(positives.total() / len(train), 8),
        "balanced_expected_informative_rate": round(mean(rates.values()), 8),
    }
    # Pool all actual draws across seeds and completed epochs, including repeats.
    for model in ("fusion_uniform", "fusion_balanced"):
        draws, epochs = Counter(), Counter()
        for row in sampled:
            if row["model"] == model:
                n = int(row["examples_drawn"])
                draws[row["event"]] += n
                epochs[row["seed"], row["epoch"]] += n
        assert set(epochs.values()) == {len(train)} and draws.keys() == sizes.keys()
        result[model] = {
            "epochs": len(epochs),
            "draws": draws.total(),
            "event_share": {k: round(draws[k] / draws.total(), 8) for k in rates},
        }
    return result


def analyse(part):
    """Validate the prediction rows and summarise each model over three seeds."""
    is_a = part == "part_a"
    source = DATA / "coursework_splits" / (part if is_a else "part_c2_event_split")
    results = ROOT / "results" / part
    splits = {s: read_rows(source / f"{s}.tsv") for s in ("train", "dev", "test")}
    duplicate_ids = repeated_images(splits)
    runs = read_rows(results / "runs.csv")
    predictions = defaultdict(list)
    for row in read_rows(results / "predictions.csv"):
        predictions[row["model"], row["seed"]].append(row)

    # Check both order and identity before comparing predictions across models.
    identities = [(r["tweet_id"], r["image_id"], r["label"]) for r in splits["test"]]
    assert len({image for _, image, _ in identities}) == len(identities)
    class_scores, macro, sensitivity = {}, {}, {}
    for run in runs:
        key = run["model"], run["seed"]
        rows = predictions[key]
        assert [(r["tweet_id"], r["image_id"], r["label"]) for r in rows] == identities
        class_scores[key] = class_f1(rows)
        macro[key] = mean(class_scores[key].values())
        assert abs(macro[key] - float(run["test_macro_f1"])) < 1e-10, key
        kept = [r for r in rows if r["image_id"] not in duplicate_ids]
        sensitivity[key] = mean(class_f1(kept).values())

    output = {
        "text_coverage": text_coverage(splits, 6486 if is_a else 6829),
        "test_pairs_with_repeated_image": len(duplicate_ids),
        "test_pairs_after_exclusion": len(identities) - len(duplicate_ids),
        "mean_test_scores": {},
    }
    # Average F1 across seeds, never pool their predictions into a single run.
    for model in sorted({r["model"] for r in runs}):
        keys = [(model, seed) for seed in (("",) if model == "majority" else SEEDS)]
        output["mean_test_scores"][model] = {
            **{
                f"f1_{label}": round(mean(class_scores[k][label] for k in keys), 8)
                for label in LABELS
            },
            "macro_f1": round(mean(macro[k] for k in keys), 8),
            "macro_f1_without_repeats": round(mean(sensitivity[k] for k in keys), 8),
        }
    if is_a:
        output["fusion_cases"] = fusion_cases(predictions, runs)
    else:
        output["event_mix"] = event_mix(
            splits["train"], read_rows(results / "sampled_events.csv")
        )
        output["balanced_minus_uniform_macro_f1_by_seed"] = {
            s: round(macro["fusion_balanced", s] - macro["fusion_uniform", s], 8) for s in SEEDS
        }
    return output


def five_class_scores():
    """Rebuild Part B metrics from the agreed labels and per-pair probabilities."""
    directory = ROOT / "results" / "part_b"
    splits = {
        name: read_rows(DATA / "coursework_splits" / "part_b_5class" / f"{name}.tsv")
        for name in ("train", "dev", "test")
    }
    repeats = repeated_images(splits)
    truth = {(r["tweet_id"], r["image_id"]): r["label"] for r in splits["test"]}
    labels = sorted(set(truth.values()))
    assert len(truth) == 955 and len(labels) == 5
    runs = {
        (r["experiment"], r["seed"]): r for r in read_rows(directory / "results_by_seed.csv")
    }
    models = ("b-text", "b-image", "b-fusion-ce", "b-fusion-weighted")
    assert set(runs) == {(model, seed) for model in models for seed in SEEDS}
    grouped = defaultdict(list)
    for row in read_rows(directory / "predictions.csv"):
        key = row["experiment"], row["seed"]
        probs = {label: float(row[f"p_{label}"]) for label in labels}
        assert all(0 <= v <= 1 for v in probs.values()) and abs(sum(probs.values()) - 1) < 1e-5
        assert row["predicted_label"] == max(probs, key=probs.get)
        grouped[key].append(row)
    assert grouped.keys() == runs.keys()

    def scores(rows):
        """Compute one-vs-rest F1, retaining classes with no predicted positives."""
        actual = Counter(r["true_label"] for r in rows)
        predicted = Counter(r["predicted_label"] for r in rows)
        hits = Counter(r["true_label"] for r in rows if r["true_label"] == r["predicted_label"])
        f1 = {c: 2 * hits[c] / (actual[c] + predicted[c]) for c in labels}
        return {
            "macro_f1": mean(f1.values()),
            "weighted_f1": sum(actual[c] * f1[c] for c in labels) / len(rows),
            "accuracy": sum(hits.values()) / len(rows),
            "affected_individuals_correct": hits["affected_individuals"],
        }

    reduced = {}
    for key, rows in grouped.items():
        actual = {(r["tweet_id"], r["image_id"]): r["true_label"] for r in rows}
        assert actual == truth and len(rows) == len(truth), key
        for metric, value in scores(rows).items():
            assert abs(value - float(runs[key][metric])) < 1e-10, (key, metric)
        reduced[key] = scores([r for r in rows if r["image_id"] not in repeats])["macro_f1"]

    return {
        "test_pairs_with_repeated_image": len(repeats),
        "mean_test_scores": {
            model: {
                "macro_f1": round(mean(float(runs[model, s]["macro_f1"]) for s in SEEDS), 8),
                "macro_f1_without_repeats": round(mean(reduced[model, s] for s in SEEDS), 8),
            }
            for model in models
        },
    }


if __name__ == "__main__":
    report = {
        "part_a": analyse("part_a"),
        "part_b": five_class_scores(),
        "part_c2": analyse("part_c2"),
    }
    path = ROOT / "results" / "diagnostics.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("All three experiments verified. Wrote results/diagnostics.json.")
