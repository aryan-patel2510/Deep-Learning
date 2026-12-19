"""Export a finished Part B run as reviewable evidence: tables, predictions, figures and checkpoint.

The training and evaluation commands write many small files under the run directory. This script
collects them into one folder with the formats used elsewhere in the repository.

  python part-b/publish.py --run checkpoints/reproduction/part_b                    # preview only
  python part-b/publish.py --run checkpoints/reproduction/part_b --destination results/part_b --replace

Without --destination the files go to <run>/published/, so published results are never changed by
accident. --replace is required to write into a folder that already holds results.
"""

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = {
    "b-text": "TextCNN",
    "b-image": "Image only",
    "b-fusion-ce": "Fusion",
    "b-fusion-weighted": "Weighted fusion",
}
LABELS = (  # data.HUMANITARIAN order, which the evaluation files use
    "affected_individuals", "infrastructure_and_utility_damage",
    "rescue_volunteering_or_donation_effort", "other_relevant_information", "not_humanitarian",
)
SHORT = {
    "affected_individuals": "Affected\nindividuals",
    "infrastructure_and_utility_damage": "Infrastructure\nand utilities",
    "rescue_volunteering_or_donation_effort": "Rescue, volunteering\nor donations",
    "other_relevant_information": "Other relevant\ninformation",
    "not_humanitarian": "Not\nhumanitarian",
}
# Reference palette: categorical slots 1-4 (fixed order), sequential blue ramp, text inks.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")
RAMP = ("#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
COLUMN = {  # compact predicted-class labels so neighbouring ticks do not collide
    "affected_individuals": "Affected",
    "infrastructure_and_utility_damage": "Infra-\nstructure",
    "rescue_volunteering_or_donation_effort": "Rescue,\ndonations",
    "other_relevant_information": "Other\ninformation",
    "not_humanitarian": "Not\nhumanitarian",
}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load(run):
    """Locate every file of the final Part B evaluation and its training runs."""
    evaluation = run / "final" / "evaluation" / "part-b"
    if not (evaluation / "results_by_seed.csv").is_file():
        raise FileNotFoundError(f"No final Part B evaluation in {evaluation}. Run --stage evaluate first.")
    by_seed = read_csv(evaluation / "results_by_seed.csv")
    plans = json.loads((evaluation / "selection_before_evaluation.json").read_text(encoding="utf-8"))
    found = {(row["experiment"], int(row["seed"])) for row in by_seed}
    expected = {(name, seed) for name in MODELS for seed in (0, 1, 2)}
    if found != expected or set(plans) != set(MODELS):
        raise ValueError("Expected one final test result per model and seed 0, 1 and 2.")
    runs = {}
    for row in by_seed:
        name, seed = row["experiment"], int(row["seed"])
        pointer = json.loads((run / "final" / name / f"seed-{seed}" / "latest.json").read_text(encoding="utf-8"))
        runs[name, seed] = {
            "row": row, "training": pointer,
            "evaluation_dir": evaluation / name / row["evaluation_run_id"],
            "training_dir": run / "final" / name / f"seed-{seed}" / pointer["run_id"],
        }
    return evaluation, by_seed, plans, runs


def per_class_tables(runs, plans):
    rows = []
    for (name, seed), item in sorted(runs.items(), key=lambda kv: (list(MODELS).index(kv[0][0]), kv[0][1])):
        metrics = json.loads((item["evaluation_dir"] / "metrics.json").read_text(encoding="utf-8"))["complete"]
        for label in LABELS:
            scores = metrics["per_class"][label]
            rows.append({"experiment": name, "seed": seed, "class": label,
                         "representative_seed": seed == plans[name]["confusion_seed"], **scores})
    summary = []
    groups = defaultdict(list)
    for row in rows:
        groups[row["experiment"], row["class"]].append(row)
    for (name, label), entries in groups.items():
        result = {"experiment": name, "class": label, "support": entries[0]["support"]}
        for metric in ("precision", "recall", "f1", "correct"):
            values = [entry[metric] for entry in entries]
            result[f"{metric}_mean"] = mean(values)
            result[f"{metric}_std"] = stdev(values)
        summary.append(result)
    return rows, summary


def predictions(runs):
    rows = []
    for (name, seed), item in sorted(runs.items(), key=lambda kv: (list(MODELS).index(kv[0][0]), kv[0][1])):
        for sample in read_csv(item["evaluation_dir"] / "complete_predictions.csv"):
            rows.append({
                "experiment": name, "seed": seed, "tweet_id": sample["tweet_id"],
                "image_id": sample["image_id"], "event_name": sample["event_name"], "image": sample["image"],
                "true_label": sample["true_label"], "predicted_label": sample["predicted_label"],
                **{f"p_{label}": sample[f"p_{label}"] for label in LABELS},
            })
    return rows


def confusion_matrices(runs, plans):
    result = {"labels": list(LABELS), "rows": "true class", "columns": "predicted class", "split": "test",
              "selection": "seed with the median validation macro-F1, chosen before test scoring", "models": {}}
    for name in MODELS:
        seed = plans[name]["confusion_seed"]
        table = read_csv(runs[name, seed]["evaluation_dir"] / "complete_confusion_matrix.csv")
        matrix = [[int(row[label]) for label in LABELS] for row in table]
        if [row["actual"] for row in table] != list(LABELS):
            raise ValueError(f"Unexpected class order in the {name} confusion matrix.")
        result["models"][name] = {"seed": seed, "matrix": matrix}
    return result


def learning_curves(runs):
    rows = []
    for (name, seed), item in sorted(runs.items(), key=lambda kv: (list(MODELS).index(kv[0][0]), kv[0][1])):
        for row in read_csv(item["training_dir"] / "learning_curve.csv"):
            rows.append({"experiment": name, "seed": seed, "epoch": int(row["epoch"]),
                         "training_loss": float(row["training_loss"]),
                         "validation_loss": float(row["validation_loss"]),
                         "validation_macro_f1": float(row["validation_macro_f1"]),
                         "selected": int(row["epoch"]) == int(item["training"]["selected_epoch"])})
    return rows


def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#bdbdbd")
    axis.tick_params(colors=INK_2, labelsize=8)
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def plot_confusion(path, matrices):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.5), layout="constrained")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", RAMP)
    for axis, (name, entry) in zip(axes.flat, matrices["models"].items()):
        counts = np.array(entry["matrix"])
        recall = counts / counts.sum(axis=1, keepdims=True)
        axis.imshow(recall, cmap=cmap, vmin=0, vmax=1)
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                dark = recall[i, j] > 0.55
                axis.text(j, i, f"{counts[i, j]}\n{recall[i, j]:.0%}", ha="center", va="center", fontsize=8,
                          color="white" if dark else INK, fontweight="bold" if i == j else "normal")
        axis.set_xticks(range(len(LABELS)), [COLUMN[label] for label in LABELS], fontsize=7.5, color=INK_2)
        axis.set_yticks(range(len(LABELS)), [SHORT[label] for label in LABELS], fontsize=7.5, color=INK_2)
        axis.set_xlabel("Predicted class", color=INK_2, fontsize=9)
        axis.set_ylabel("True class", color=INK_2, fontsize=9)
        axis.set_title(f"{MODELS[name]} (seed {entry['seed']})", loc="left", color=INK, fontsize=11)
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.suptitle("Part B test confusion matrices: count and share of each true class",
                 x=0.01, ha="left", color=INK, fontsize=13)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_curves(path, curves):
    fig, axes = plt.subplots(2, len(MODELS), figsize=(15, 6.6), sharex=True, layout="constrained")
    for column, name in enumerate(MODELS):
        for seed, colour in zip((0, 1, 2), SERIES):
            rows = [row for row in curves if row["experiment"] == name and row["seed"] == seed]
            epochs = [row["epoch"] for row in rows]
            selected = next(row for row in rows if row["selected"])
            axes[0, column].plot(epochs, [row["training_loss"] for row in rows], color=colour, lw=2,
                                 label=f"Seed {seed}")
            axes[0, column].plot(epochs, [row["validation_loss"] for row in rows], color=colour, lw=2, ls="--")
            axes[1, column].plot(epochs, [row["validation_macro_f1"] for row in rows], color=colour, lw=2)
            axes[1, column].plot(selected["epoch"], selected["validation_macro_f1"], "o", ms=8, color=colour,
                                 markeredgecolor="white", markeredgewidth=2)
        axes[0, column].set_title(MODELS[name], loc="left", color=INK, fontsize=11)
        axes[1, column].set_xlabel("Epoch", color=INK_2, fontsize=9)
        axes[1, column].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        for axis in axes[:, column]:
            style(axis)
    axes[0, 0].set_ylabel("Cross-entropy\n(solid: training, dashed: validation)", color=INK_2, fontsize=9)
    axes[1, 0].set_ylabel("Validation macro-F1\n(dot: selected epoch)", color=INK_2, fontsize=9)
    axes[0, -1].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("Part B learning curves for seeds 0, 1 and 2", x=0.01, ha="left", color=INK, fontsize=13)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_per_class(path, summary):
    fig, axis = plt.subplots(figsize=(12, 4.6), layout="constrained")
    width = 0.19
    for k, (name, colour) in enumerate(zip(MODELS, SERIES)):
        rows = {row["class"]: row for row in summary if row["experiment"] == name}
        x = np.arange(len(LABELS)) + (k - 1.5) * (width + 0.01)
        values = [rows[label]["f1_mean"] for label in LABELS]
        errors = [rows[label]["f1_std"] for label in LABELS]
        axis.bar(x, values, width, color=colour, label=MODELS[name], edgecolor="white", linewidth=1)
        axis.errorbar(x, values, yerr=errors, fmt="none", ecolor=INK_2, elinewidth=1, capsize=2)
        for position, value in zip(x, values):
            if value == 0:  # a zero bar is invisible, so say so
                axis.text(position, 0.01, "0", ha="center", va="bottom", fontsize=8, color=INK_2)
    supports = {row["class"]: row["support"] for row in summary}
    axis.set_xticks(range(len(LABELS)), [f"{SHORT[label]}\n(n = {supports[label]})" for label in LABELS],
                    fontsize=8, color=INK_2)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Test F1 (mean ± SD, 3 seeds)", color=INK_2, fontsize=9)
    axis.legend(frameon=False, fontsize=8, ncols=4, loc="upper left", labelcolor=INK)
    style(axis)
    axis.grid(axis="x", visible=False)
    fig.suptitle("Part B F1 by class", x=0.01, ha="left", color=INK, fontsize=13)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def flags(record):
    """Rebuild the hardware and energy options recorded with each run."""
    hardware = record["hardware"]
    return (f"--device {hardware['device']} --threads {hardware['cpu_threads_for_torch']} "
            f"--cpu-w {record['cpu_w_assumed']:g} --ram-w {record['ram_w_assumed']:g} --output <output>")


def plot_model_comparison(path, by_seed):
    """Left: mean test macro-F1 per model. Right: the two fusion losses paired by seed."""
    scores = defaultdict(dict)
    for row in by_seed:
        scores[row["experiment"]][int(row["seed"])] = float(row["macro_f1"])
    fig, (overview, paired) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained",
                                           gridspec_kw={"width_ratios": [1.4, 1]})
    for i, (name, colour) in enumerate(zip(MODELS, SERIES)):
        values = list(scores[name].values())
        centre, spread = mean(values), stdev(values)
        overview.barh(i, centre, xerr=spread, height=0.55, color=colour, capsize=3,
                      error_kw={"ecolor": INK_2, "elinewidth": 1})
        overview.text(centre + spread + 0.015, i, f"{centre:.4f} ± {spread:.4f}", va="center", fontsize=8, color=INK)
    overview.set_yticks(range(len(MODELS)), MODELS.values(), color=INK, fontsize=9)
    overview.invert_yaxis()
    overview.set_xlim(0, 1)
    overview.set_xlabel("Test macro-F1 (mean ± SD, 3 seeds)", color=INK_2, fontsize=9)
    overview.set_title("Model comparison", loc="left", color=INK, fontsize=11)
    style(overview)
    overview.grid(axis="y", visible=False)
    for seed, colour in zip((0, 1, 2), SERIES):
        values = [scores["b-fusion-ce"][seed], scores["b-fusion-weighted"][seed]]
        paired.plot([0, 1], values, "o-", color=colour, lw=2, ms=8, markeredgecolor="white",
                    markeredgewidth=2, label=f"Seed {seed}")
        paired.text(1.05, values[1], f"{values[1]:.3f}", va="center", fontsize=8, color=INK)
        paired.text(-0.05, values[0], f"{values[0]:.3f}", va="center", ha="right", fontsize=8, color=INK)
    paired.set_xticks([0, 1], ["Ordinary loss", "Weighted loss"], color=INK, fontsize=9)
    paired.set_xlim(-0.35, 1.35)
    paired.set_ylabel("Test macro-F1", color=INK_2, fontsize=9)
    paired.set_title("Effect of class weighting, paired by seed", loc="left", color=INK, fontsize=11)
    paired.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    style(paired)
    paired.grid(axis="x", visible=False)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def run_config(run, runs, plans, selected, hardware_note):
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run / "run_log").glob("*.json"))]
    final = [r for r in records if r["phase"] == "training" and r["run_type"] == "final"]
    first = final[0]
    training = runs["b-fusion-weighted", 0]["training"]
    return {
        "task": "CrisisMMD v2.0 agreed-label humanitarian task, five classes",
        "splits": "datasets/coursework_splits/part_b_5class (6,126 / 998 / 955 pairs)",
        "dataset_sha256": training["dataset_sha256"],
        "models": MODELS, "seeds": [0, 1, 2],
        "optimiser": "Adam", "learning_rate": training["lr"], "batch_size": training["batch_size"],
        "epoch_budget": training["epochs"], "early_stopping_patience": training["patience"],
        "class_weight": "N / (5 n_c) from training labels, power "
                        f"{runs['b-fusion-weighted', 0]['training']['class_weight_power']}",
        "selection": "Representative seed per model by median validation macro-F1; preferred model by mean "
                     "validation macro-F1. Both chosen before test scoring.",
        "representative_seeds": {name: plan["confusion_seed"] for name, plan in plans.items()},
        "selected_checkpoint": selected,
        "hardware": first["hardware"],
        "hardware_note": hardware_note,
        "commands": [
            f"part-b/train.py cache --cache-part B {flags(first)}",
            f"part-b/train.py part-b {flags(first)}",
            f"part-b/train.py cache --cache-part B --cache-mode test {flags(first)}",
            f"part-b/train.py part-b --stage evaluate {flags(first)}",
            f"part-b/train.py impact-report {flags(first)}",
            "part-b/publish.py --run <output> --destination results/part_b --replace",
        ],
        "energy_method": first["energy_method"],
        "energy_assumptions": {key: first[key] for key in
                               ("cpu_w_assumed", "gpu_w_assumed", "ram_w_assumed", "pue_assumed",
                                "carbon_intensity_gco2e_per_kwh", "carbon_intensity_source",
                                "energy_sensitivity", "grid_sensitivity")},
        "ledger_records": len(records),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=ROOT / "checkpoints" / "reproduction" / "part_b")
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--replace", action="store_true", help="Allow writing over existing results.")
    parser.add_argument("--hardware-note", default="", help="Plain description of the machine, e.g. laptop model.")
    args = parser.parse_args()
    run = args.run.resolve()
    destination = (args.destination or run / "published").resolve()
    if destination.is_dir() and any(destination.iterdir()) and not args.replace and args.destination:
        parser.error(f"{destination} already holds files. Add --replace to overwrite them.")

    evaluation, by_seed, plans, runs = load(run)
    destination.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(evaluation / "results_by_seed.csv", destination / "results_by_seed.csv")
    shutil.copyfile(evaluation / "mean_std.csv", destination / "mean_std.csv")
    shutil.copyfile(evaluation / "review_cases.csv", destination / "review_cases.csv")
    write_json(destination / "selection_before_evaluation.json", plans)

    per_class, per_class_summary = per_class_tables(runs, plans)
    write_csv(destination / "per_class.csv", per_class)
    write_csv(destination / "per_class_mean_std.csv", per_class_summary)
    write_csv(destination / "predictions.csv", predictions(runs))
    matrices = confusion_matrices(runs, plans)
    write_json(destination / "confusion_matrices.json", matrices)
    curves = learning_curves(runs)
    write_csv(destination / "learning_curves.csv", curves)

    plot_confusion(destination / "confusion_matrices.png", matrices)
    plot_curves(destination / "learning_curves.png", curves)
    plot_per_class(destination / "per_class_f1.png", per_class_summary)
    plot_model_comparison(destination / "model_comparison.png", by_seed)

    chosen = json.loads((evaluation / "selected_checkpoint.json").read_text(encoding="utf-8"))
    name = f"{chosen['experiment'].removeprefix('b-').replace('-', '_')}_seed{chosen['seed']}_best.pt"
    shutil.copyfile(runs[chosen["experiment"], chosen["seed"]]["training_dir"] / "checkpoint.pt", destination / name)
    selected = {"file": name, "experiment": chosen["experiment"], "seed": chosen["seed"],
                "selected_epoch": chosen["selected_epoch"], "validation_macro_f1": chosen["validation_macro_f1"]}
    write_json(destination / "run_config.json", run_config(run, runs, plans, selected, args.hardware_note))

    # Energy ledger and the report produced by `train.py impact-report`.
    environmental = destination / "environmental"
    environmental.mkdir(exist_ok=True)
    impact = run / "impact"
    for path in sorted(impact.iterdir()) if impact.is_dir() else []:
        if path.suffix in (".csv", ".json", ".png"):
            shutil.copyfile(path, environmental / path.name)
    if (run / "experiment_log.csv").is_file():
        # environmental_impact.py turns this ledger into run_log.csv with the shared power profiles.
        shutil.copyfile(run / "experiment_log.csv", environmental / "impact_ledger.csv")

    summary = {row["experiment"]: row for row in read_csv(destination / "mean_std.csv")}
    for model, label in MODELS.items():
        row = summary[model]
        print(f"{label:16s} macro-F1 {float(row['macro_f1_mean']):.4f} ± {float(row['macro_f1_std']):.4f}  "
              f"accuracy {float(row['accuracy_mean']):.4f}")
    print(f"Selected checkpoint: {name}")
    print(f"Evidence: {destination}")


if __name__ == "__main__":
    main()
