"""Choose representative runs before testing and write per-pair and per-class results."""

from collections import defaultdict
from statistics import mean, median_low, stdev

import numpy as np

import data
from engine import SEEDS, detailed_scores, macro, options, predictions, restore
from impact import Run, write_csv, write_json
from models import EXPERIMENTS


def selection(args, name, spec, features):
    seeds = (0,) if args.smoke else SEEDS
    if spec.modality not in ("majority", "independent"):
        return [restore(args, name, spec, seed) for seed in seeds]
    entries = []
    for seed in ((None,) if spec.modality == "majority" else seeds):
        sources = {}
        if spec.modality == "independent":
            sources = {n: restore(args, n, EXPERIMENTS[n], seed) for n in ("c3-text", "c3-image")}
        config = {"seed": seed, "sources": sources}
        anticipated = options(args, spec, data.COUNTS[spec.part][1], "dev")
        with Run(args, name, spec.part, "validation_selection", seed, **anticipated) as run:
            run.begin_work()
            targets, probabilities = predictions(args, name, spec, "dev", config, features)["complete"]
            score = macro(targets, probabilities.argmax(1), len(data.labels(spec)))
            run.record.update(options(args, spec, len(targets), "dev"))
            run.record.update(validation_macro_f1=score, checkpoint_reused=bool(sources),
                              cache_reused=bool(sources))
        entries.append({
            **config, "validation_macro_f1": score, "selected_epoch": None,
            "trainable_parameters": sum(item["trainable_parameters"] for item in sources.values()),
            "training_time_s": sum(item["training_time_s"] for item in sources.values()),
        })
    return entries


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["experiment"], row["condition"])].append(row)
    output = []
    for (name, condition), entries in groups.items():
        result = {"experiment": name, "condition": condition, "runs": len(entries)}
        for metric in ("macro_f1", "weighted_f1", "accuracy", "text_macro_f1", "image_macro_f1",
                       "joint_correctness", "informative_precision", "informative_recall", "affected_individuals_correct"):
            if metric in entries[0]:
                values = [entry[metric] for entry in entries]
                result[f"{metric}_mean"] = mean(values)
                result[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
        output.append(result)
    return output


def save_predictions(path, source, expected, probabilities, label_names, condition):
    actual = probabilities.argmax(1)
    masks = data.availability(len(source), condition).tolist()
    rows = []
    for sample, truth, prediction, confidence, (text, image) in zip(source, expected, actual, probabilities, masks):
        row = {
            "tweet_id": sample["tweet_id"], "image_id": sample["image_id"], "image": sample["image"],
            "event_name": sample["event_name"], "tweet_text": sample["tweet_text"],
            "true_label": label_names[truth], "predicted_label": label_names[prediction],
            "text_present": int(text), "image_present": int(image),
        }
        if label_names == data.JOINT:
            grid = confidence.reshape(2, 2)
            row.update(
                true_text_label=data.BINARY[truth // 2], true_image_label=data.BINARY[truth % 2],
                predicted_text_label=data.BINARY[grid.sum(1).argmax()],
                predicted_image_label=data.BINARY[grid.sum(0).argmax()],
            )
        row.update({f"p_{label}": float(value) for label, value in zip(label_names, confidence)})
        rows.append(row)
    write_csv(path, rows)


def review(args, directory, split, names, seed, scored):
    preferred = names[0]
    spec = EXPERIMENTS[preferred]
    targets = scored[preferred][0]
    predicted = {name: item[1].argmax(1) for name, item in scored.items()}
    primary = predicted[preferred]
    correct = primary == targets
    with Run(args, preferred, spec.part, "error_analysis", seed,
             **options(args, spec, len(targets), split)) as run:
        run.begin_work()
        if spec.part == "A":
            others_correct = np.stack([predicted[name] == targets for name in names[1:]])
            helpful = list(np.flatnonzero(correct & ~others_correct.all(0)))
            failed = list(np.flatnonzero(~correct & others_correct.any(0)))
            failed += list(np.flatnonzero(~correct & ~others_correct.any(0)))
            picks = [(i, "fusion_helped") for i in helpful[:3]]
            picks += [(i, "fusion_failed") for i in failed[:6 - len(picks)]]
            picks += [(i, "fusion_helped") for i in helpful[3:3 + (6 - len(picks))]]
        else:
            errors = np.flatnonzero(~correct)
            affected_index = data.HUMANITARIAN.index("affected_individuals")
            order = sorted(errors, key=lambda i: (targets[i] != affected_index,
                                                    predicted[names[1]][i] != targets[i]))
            picks = [(i, "classification_error") for i in order[:4]]
        samples = data.read_rows(args.dataset, spec.part, split, args.smoke)
        label_names = data.labels(spec)
        review_rows = []
        for index, reason in picks:
            sample = samples[index]
            review_rows.append({
                "seed": seed, "case": reason, "tweet_id": sample["tweet_id"], "image": sample["image"],
                "tweet_text": sample["tweet_text"], "true_label": label_names[targets[index]],
                **{name: label_names[predicted[name][index]] for name in names},
            })
        write_csv(directory / "review_cases.csv", review_rows)
        run.record["cases_selected"] = len(review_rows)


def evaluate(args, selector, names, features, test_features):
    plans = {}
    for name in names:
        spec = EXPERIMENTS[name]
        entries = selection(args, name, spec, features)
        ordered = sorted(entries, key=lambda item: (item["validation_macro_f1"], item["seed"] or 0))
        plans[name] = {"runs": entries, "confusion_seed": ordered[len(ordered) // 2]["seed"]}

    destination = args.output / args.run_type / "evaluation" / selector
    choices = {name: items["confusion_seed"] for name, items in plans.items()}
    write_json(destination / "selection_before_evaluation.json", plans)
    if selector in ("part-a", "part-b"):
        learned = [name for name in names if EXPERIMENTS[name].modality != "majority"]
        chosen = max(learned, key=lambda name: mean(x["validation_macro_f1"] for x in plans[name]["runs"]))
        preferred = next(x for x in plans[chosen]["runs"] if x["seed"] == choices[chosen])
        write_json(destination / "selected_checkpoint.json", preferred)

    split = "test" if args.run_type == "final" else "dev"
    rows = []
    review_predictions = {}
    # Compare the two Part B losses at the same seed for the four worked examples.
    # Each model's confusion matrix still uses its own median validation run.
    review_groups = {"part-a": ("a-fusion-cnn", "a-text", "a-image"),
                     "part-b": ("b-fusion-weighted", "b-fusion-ce")}
    review_names = review_groups.get(selector, ())
    for name, plan in plans.items():
        spec = EXPERIMENTS[name]
        names_for_score = data.labels(spec)
        for config in plan["runs"]:
            seed = config["seed"]
            anticipated = options(args, spec, data.COUNTS[spec.part][data.SPLITS.index(split)], split)
            with Run(args, name, spec.part, "evaluation", seed, **anticipated) as run:
                run.record.update(validation_macro_f1=config["validation_macro_f1"],
                                  checkpoint_reused=spec.modality != "majority",
                                  cache_reused=spec.use_image or spec.modality == "independent")
                run.begin_work()
                source = data.read_rows(args.dataset, spec.part, split, args.smoke)
                run.record.update(options(args, spec, len(source), split))
                if "lr" in config:
                    run.record.update(learning_rate=config["lr"], epoch_budget=config["epochs"],
                                      class_weight_power=config.get("class_weight_power"),
                                      early_stopping_patience=config["patience"])
                by_condition = predictions(args, name, spec, split, config,
                                           test_features if split == "test" else features)
                if name in review_names and seed == choices[review_names[0]]:
                    review_predictions[name] = by_condition["complete"]
                report = {}
                directory = destination / name / run.id
                for condition, (targets, probabilities) in by_condition.items():
                    scores, matrix = detailed_scores(targets, probabilities, spec)
                    report[condition] = scores
                    save_predictions(directory / f"{condition}_predictions.csv", source, targets,
                                     probabilities, names_for_score, condition)
                    if seed == plan["confusion_seed"]:
                        write_csv(directory / f"{condition}_confusion_matrix.csv", [
                            {"actual": label, **dict(zip(names_for_score, matrix[i].tolist()))}
                            for i, label in enumerate(names_for_score)
                        ])
                    result = {key: value for key, value in scores.items() if key != "per_class"}
                    if "informative" in scores["per_class"]:
                        stats = scores["per_class"]["informative"]
                        result.update(informative_precision=stats["precision"], informative_recall=stats["recall"])
                    if spec.part == "B":
                        rare = scores["per_class"]["affected_individuals"]
                        result.update(affected_individuals_correct=rare["correct"],
                                      affected_individuals_support=rare["support"])
                    rows.append({
                        "experiment": name, "seed": seed, "split": split, "condition": condition,
                        "evaluation_run_id": run.id, "validation_macro_f1": config["validation_macro_f1"],
                        "selected_epoch": config["selected_epoch"],
                        "trainable_parameters": config["trainable_parameters"],
                        "training_time_s": config["training_time_s"], **result,
                    })
                measured = float(np.mean([score["macro_f1"] for score in report.values()]))
                run.record["metrics_by_condition"] = {key: scores["macro_f1"] for key, scores in report.items()}
                run.record["test_macro_f1" if split == "test" else "validation_macro_f1"] = measured
                run.record["training_run_ids"] = [item["run_id"] for item in config.get("sources", {}).values()]
                if "run_id" in config:
                    run.record["training_run_ids"].append(config["run_id"])
                write_json(directory / "metrics.json", report)
            print(f"{name} seed={seed} {split}_macro_f1={measured:.4f}", flush=True)
    if review_names:
        review(args, destination, split, review_names, choices[review_names[0]], review_predictions)
    write_csv(destination / "results_by_seed.csv", rows)
    write_csv(destination / "mean_std.csv", summarize(rows))
    print(f"Evaluation: {destination}", flush=True)
