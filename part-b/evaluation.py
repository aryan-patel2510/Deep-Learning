"""Choose representative runs before testing and write per-pair and per-class results."""

from collections import defaultdict
from statistics import mean, stdev

import numpy as np

import data
from engine import SEEDS, detailed_scores, options, predictions, restore
from impact import Run, write_csv, write_json
from models import EXPERIMENTS


def summarise(rows):
    """Compute means and sample standard deviations across independent fits."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["experiment"], row["condition"])].append(row)
    output = []
    for (name, condition), entries in groups.items():
        result = {"experiment": name, "condition": condition, "runs": len(entries)}
        for metric in ("macro_f1", "weighted_f1", "accuracy", "affected_individuals_correct"):
            if metric in entries[0]:
                values = [entry[metric] for entry in entries]
                result[f"{metric}_mean"] = mean(values)
                result[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
        output.append(result)
    return output


def save_predictions(path, source, expected, probabilities, label_names):
    """Write one row per pair with all five probabilities in the agreed label order."""
    actual = probabilities.argmax(1)
    rows = []
    for sample, truth, prediction, confidence in zip(source, expected, actual, probabilities):
        row = {
            "tweet_id": sample["tweet_id"],
            "image_id": sample["image_id"],
            "image": sample["image"],
            "event_name": sample["event_name"],
            "tweet_text": sample["tweet_text"],
            "true_label": label_names[truth],
            "predicted_label": label_names[prediction],
            "text_present": 1,
            "image_present": 1,
        }
        row.update(
            {f"p_{label}": float(value) for label, value in zip(label_names, confidence)}
        )
        rows.append(row)
    write_csv(path, rows)


def review(args, directory, split, names, seed, scored):
    """Compare the two losses at the same seed, prioritising missed affected individuals."""
    preferred = names[0]
    spec = EXPERIMENTS[preferred]
    targets = scored[preferred][0]
    predicted = {name: item[1].argmax(1) for name, item in scored.items()}
    primary = predicted[preferred]
    correct = primary == targets
    with Run(
        args,
        preferred,
        spec.part,
        "error_analysis",
        seed,
        **options(args, spec, len(targets), split),
    ) as run:
        run.begin_work()
        errors = np.flatnonzero(~correct)
        affected_index = data.HUMANITARIAN.index("affected_individuals")
        order = sorted(
            errors,
            key=lambda i: (targets[i] != affected_index, predicted[names[1]][i] != targets[i]),
        )
        picks = [(i, "classification_error") for i in order[:4]]
        samples = data.read_rows(args.dataset, spec.part, split, args.smoke)
        label_names = data.HUMANITARIAN
        review_rows = []
        for index, reason in picks:
            sample = samples[index]
            review_rows.append(
                {
                    "seed": seed,
                    "case": reason,
                    "tweet_id": sample["tweet_id"],
                    "image": sample["image"],
                    "tweet_text": sample["tweet_text"],
                    "true_label": label_names[targets[index]],
                    **{name: label_names[predicted[name][index]] for name in names},
                }
            )
        write_csv(directory / "review_cases.csv", review_rows)
        run.record["cases_selected"] = len(review_rows)


def evaluate(args, selector, names, features, test_features):
    """Record validation decisions before accessing the held-out evaluation pairs."""
    plans = {}
    for name in names:
        spec = EXPERIMENTS[name]
        seeds = (0,) if args.smoke else SEEDS
        entries = [restore(args, name, spec, seed) for seed in seeds]
        ordered = sorted(
            entries, key=lambda item: (item["validation_macro_f1"], item["seed"] or 0)
        )
        plans[name] = {"runs": entries, "confusion_seed": ordered[len(ordered) // 2]["seed"]}

    destination = args.output / args.run_type / "evaluation" / selector
    choices = {name: items["confusion_seed"] for name, items in plans.items()}
    write_json(destination / "selection_before_evaluation.json", plans)
    if selector == "part-b":
        chosen = max(
            names, key=lambda name: mean(x["validation_macro_f1"] for x in plans[name]["runs"])
        )
        preferred = next(x for x in plans[chosen]["runs"] if x["seed"] == choices[chosen])
        write_json(destination / "selected_checkpoint.json", preferred)

    split = "test" if args.run_type == "final" else "dev"
    rows = []
    review_predictions = {}
    # Compare the two Part B losses at the same seed for the four worked examples.
    # Each model's confusion matrix still uses its own median validation run.
    review_names = ("b-fusion-weighted", "b-fusion-ce") if selector == "part-b" else ()
    for name, plan in plans.items():
        spec = EXPERIMENTS[name]
        names_for_score = data.HUMANITARIAN
        for config in plan["runs"]:
            seed = config["seed"]
            anticipated = options(
                args, spec, data.COUNTS[spec.part][data.SPLITS.index(split)], split
            )
            with Run(args, name, spec.part, "evaluation", seed, **anticipated) as run:
                run.record.update(
                    validation_macro_f1=config["validation_macro_f1"],
                    checkpoint_reused=True,
                    cache_reused=spec.use_image,
                )
                run.begin_work()
                source = data.read_rows(args.dataset, spec.part, split, args.smoke)
                run.record.update(options(args, spec, len(source), split))
                if "lr" in config:
                    run.record.update(
                        learning_rate=config["lr"],
                        epoch_budget=config["epochs"],
                        class_weight_power=config.get("class_weight_power"),
                        early_stopping_patience=config["patience"],
                    )
                targets, probabilities = predictions(
                    args,
                    name,
                    spec,
                    split,
                    config,
                    test_features if split == "test" else features,
                )
                if name in review_names and seed == choices[review_names[0]]:
                    review_predictions[name] = (targets, probabilities)
                report = {}
                directory = destination / name / run.id
                condition = "complete"
                scores, matrix = detailed_scores(targets, probabilities, spec)
                report[condition] = scores
                save_predictions(
                    directory / f"{condition}_predictions.csv",
                    source,
                    targets,
                    probabilities,
                    names_for_score,
                )
                if seed == plan["confusion_seed"]:
                    write_csv(
                        directory / f"{condition}_confusion_matrix.csv",
                        [
                            {"actual": label, **dict(zip(names_for_score, matrix[i].tolist()))}
                            for i, label in enumerate(names_for_score)
                        ],
                    )
                result = {key: value for key, value in scores.items() if key != "per_class"}
                rare = scores["per_class"]["affected_individuals"]
                result.update(
                    affected_individuals_correct=rare["correct"],
                    affected_individuals_support=rare["support"],
                )
                rows.append(
                    {
                        "experiment": name,
                        "seed": seed,
                        "split": split,
                        "condition": condition,
                        "evaluation_run_id": run.id,
                        "validation_macro_f1": config["validation_macro_f1"],
                        "selected_epoch": config["selected_epoch"],
                        "trainable_parameters": config["trainable_parameters"],
                        "training_time_s": config["training_time_s"],
                        **result,
                    }
                )
                measured = scores["macro_f1"]
                run.record["metrics_by_condition"] = {condition: measured}
                run.record["test_macro_f1" if split == "test" else "validation_macro_f1"] = (
                    measured
                )
                run.record["training_run_ids"] = [config["run_id"]]
                write_json(directory / "metrics.json", report)
            print(f"{name} seed={seed} {split}_macro_f1={measured:.4f}", flush=True)
    if review_names:
        review(
            args, destination, split, review_names, choices[review_names[0]], review_predictions
        )
    write_csv(destination / "results_by_seed.csv", rows)
    write_csv(destination / "mean_std.csv", summarise(rows))
    print(f"Evaluation: {destination}", flush=True)
