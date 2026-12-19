"""Rebuild the environmental logs, summaries and figures for Parts A, B and C2.

The A and C2 notebooks supply execution times. Part B reads the run ledger written by
part-b/impact.py and its earlier activity in environmental/part_b_history.json. This script never rewrites them or the
separate Word reports, so edits to the discussion survive a data refresh.
"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "environmental"
PARTS = {"A": ("partA.ipynb", "part_a", 1534), "C2": ("partC2.ipynb", "part_c2", 1114)}
STAGES = ["Development", "Final training", "Evaluation", "Part C extension", "Artefact production"]
RUN_TYPES = ("debug", "exploratory", "final", "failed")
BOUNDS = ("low", "central", "high")
FAMILIES = {
    "majority": "Majority baseline", "text_cnn": "TextCNN", "text_bilstm": "BiLSTM",
    "image_only": "Frozen ResNet18", "fusion_text_cnn": "TextCNN fusion",
    "fusion_bilstm": "BiLSTM fusion", "fusion_uniform": "Uniform fusion",
    "fusion_balanced": "Event-balanced fusion",
}
# Part B: the published run's own ledger, copied by part-b/publish.py.
PART_B_DIR = ROOT / "results" / "part_b"
PART_B_FAMILIES = {
    "b-text": "TextCNN", "b-image": "Frozen ResNet18", "b-fusion-ce": "TextCNN fusion",
    "b-fusion-weighted": "Weighted TextCNN fusion",
}
PART_B_NAMES = {"b-text": "TextCNN", "b-image": "Image only", "b-fusion-ce": "Fusion",
                "b-fusion-weighted": "Weighted fusion"}
PART_B_HARDWARE = "Linux virtual machine (aarch64, 4 vCPU) on an Apple M4 MacBook Air"
LEDGER_FIELDS = [
    "experiment_id", "part", "task", "phase", "run_type", "model", "model_family", "seed",
    "registered_utc", "training_rows", "evaluation_rows", "dataset_fraction", "batch_size",
    "epochs_run", "selected_epoch", "hardware", "device_count", "ram_gib", "power_profile",
    "runtime_seconds", "runtime_source", "runtime_lower_bound", "runtime_covered_by",
    "energy_kwh_low", "energy_kwh_central", "energy_kwh_high", "carbon_g_per_kwh", "carbon_source",
    "emissions_kgco2e_low", "emissions_kgco2e_central", "emissions_kgco2e_high",
    "validation_macro_f1", "test_macro_f1", "status", "cache_reuse", "reason",
    "training_activity", "unreported_exploration", "scaling", "excluded",
]


def read_json(path):
    """Load a saved experiment record or notebook."""
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    """Read the CSV without converting string identifiers to numbers."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, data):
    """Write portable JSON and reject non-finite measurements."""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, rows, fields):
    """Export the ledger in a consistent column order, leaving unknowns blank."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: item.get(field) for field in fields} for item in rows)


def power_watts(inputs):
    """Return facility power under one engineering scenario."""
    cpu = inputs["cpu_w"] * inputs["cpu_utilisation"]
    gpu = inputs["gpu_w"] * inputs["gpu_utilisation"]
    return (cpu + gpu + inputs["ram_w"]) * inputs["pue"]


def estimate(row, assumptions):
    """Preserve missing time and exclude activities outside the reporting boundary."""
    profile = assumptions["profiles"][row["power_profile"]]
    seconds = row.get("runtime_seconds")
    if seconds is not None and seconds < 0:
        raise ValueError(f"Negative elapsed time in {row['experiment_id']}")
    factor = assumptions["carbon_intensity_g_per_kwh"]
    result = {
        "task": "binary informativeness", "hardware": profile["hardware"],
        "device_count": profile["device_count"], "ram_gib": profile["ram_gib"],
        "carbon_g_per_kwh": factor, "carbon_source": assumptions["carbon_source"],
        "model_family": row["model"],
        **row,
    }
    known = seconds is not None and not row.get("excluded", False)
    for bound in BOUNDS:
        # One kWh equals 3,600,000 watt-seconds. The carbon factor is in grams per kWh.
        energy = seconds * power_watts(profile[bound]) / 3_600_000 if known else None
        result[f"energy_kwh_{bound}"] = energy
        result[f"emissions_kgco2e_{bound}"] = energy * factor / 1000 if known else None
    return result


# Archived runs predate the timing tags. Use their stable cell IDs so an edit
# to a comment or function name cannot silently remove an activity.
ARCHIVED_CELLS = {
    "impact-startup": {"e5c76e23", "ebefb2fa"},
    "impact-preparation": {"3a551b08", "beea1dda", "adc01ed6", "b86686c8", "7f7e4830"},
    "impact-plots": {"275773d2", "a3b84dac"},
    "impact-cases": {"fcf0ba91"},
}


def notebook_seconds(notebook, tag):
    """Sum recorded execution intervals for one activity, or return None.

    Split cells can share one historical interval. Count that interval once.
    After a fresh run each cell has its own interval, so all contribute.
    """
    intervals = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        metadata = cell.get("metadata", {})
        tags = metadata.get("tags", [])
        # Explicit tags take precedence if a cell has moved to another stage.
        tagged = any(label in ARCHIVED_CELLS for label in tags)
        matches = tag in tags if tagged else cell.get("id") in ARCHIVED_CELLS[tag]
        if not matches:
            continue
        clocks = metadata.get("execution", {})
        if "iopub.execute_input" not in clocks or "iopub.status.idle" not in clocks:
            continue

        start = datetime.fromisoformat(clocks["iopub.execute_input"].replace("Z", "+00:00"))
        end = datetime.fromisoformat(clocks["iopub.status.idle"].replace("Z", "+00:00"))
        if end < start:
            raise ValueError(f"Negative execution time for {tag} in cell {cell.get('id')}")
        intervals[start, end] = (end - start).total_seconds()
    return sum(intervals.values()) if intervals else None


def activity(part, suffix, phase, model, seconds, source, reason, profile, **details):
    """Describe one activity using the same fields as the training log."""
    return {
        "experiment_id": f"{part}-{suffix}", "part": part, "phase": phase,
        "run_type": "debug" if phase == "Development" else "final",
        "model": model, "model_family": details.pop("model_family", model),
        "runtime_seconds": seconds, "runtime_source": source, "reason": reason,
        "power_profile": profile, "status": "completed", **details,
    }


def feature_time(record):
    """Get elapsed time for this session, ignoring any earlier extraction."""
    return record["session_seconds"] if "session_seconds" in record else record["elapsed_seconds"]


def feature_activity(part, split, record, light, active, actual):
    """Charge a fresh feature pass at active power and a cache read at light power."""
    cache = "Part A frozen features"
    if part == "A":
        extracted = not record["reused"]
    else:
        # C2 can remap Part A features even when its own cache is empty.
        own_features = record["origin"] == "frozen ImageNet ResNet18 extraction"
        extracted = own_features and not record["reused_c2_cache"]
        if own_features:
            cache = "C2 frozen features"

    reason = (
        "Extract frozen image features and save the cache."
        if extracted else "Read, match or regroup frozen features for the current split."
    )
    return activity(
        part, f"CACHE-{split}", "Evaluation" if split == "test" else "Development",
        "ResNet18 feature extraction" if extracted else "ResNet18 cache access",
        feature_time(record), "feature_cache.json", reason, active if extracted else light,
        evaluation_rows=record["rows"], scaling="data",
        cache_reuse="None" if extracted else cache,
        model_family="Frozen ResNet18", **actual,
    )


def previous_extractions(feature):
    """Count the original cost of reused Part A features once per device.

    A freshly built cache already includes extraction in its session timer.
    The archived Beachcomber cache predates device logging.
    """
    by_device = {}
    for record in feature.values():
        if record["reused"]:
            by_device.setdefault(record["extraction_device"], []).append(record)

    for device, records in by_device.items():
        archived = device == "unspecified in legacy cache"
        suffix = "CACHED-FEATURE-EXTRACTION"
        source = "feature_cache.json:original_extraction_seconds"
        reason = "One-off extraction of the frozen features reused by Part A."
        if archived:
            source += "; confirmed in Beachcomber GPU log"
            reason = "One-off extraction on the RTX 4090. Both Parts A and C2 reused these frozen features."
        else:
            suffix += f"-{device}"
        yield activity(
            "A", suffix, "Development", "ResNet18 feature extraction",
            sum(row["original_extraction_seconds"] for row in records),
            source, reason, "gpu_active" if archived or device.startswith("cuda") else "cpu_active",
            evaluation_rows=sum(row["rows"] for row in records),
            scaling="data", model_family="Frozen ResNet18",
        )


def current_evidence(part, notebook_path, data_dir, test_rows):
    """Read the final run records and split shared evaluation time once."""
    notebook = read_json(notebook_path)
    config = read_json(data_dir / "run_config.json")
    fit, hardware = config["fit"], config["hardware"]
    active = "gpu_active" if fit["device"] == "cuda" else "cpu_active"
    light = "gpu_light" if fit["device"] == "cuda" else "cpu_light"
    profile_hardware = hardware["accelerator"] if fit["device"] == "cuda" else hardware["cpu"]
    actual = {"hardware": profile_hardware, "ram_gib": hardware["memory_gib"]}
    phase = "Final training" if part == "A" else "Part C extension"
    rows = []
    for run in read_json(data_dir / "experiment_log.json"):
        # The held-out score belongs to its evaluation row.
        model = run["model"]
        rows.append({
            **{key: value for key, value in run.items() if key != "test_macro_f1"},
            **actual, "phase": phase, "model_family": FAMILIES[model],
            "training_rows": run["train_rows"], "power_profile": active,
            "runtime_source": "Notebook per-run training timer, including validation and checkpointing",
            "training_activity": True, "scaling": "data",
            "cache_reuse": "Frozen ResNet18 features" if run["cached_features_used"] else "None",
            "reason": "Planned three-seed comparison with validation early stopping.",
        })

    runs = read_rows(data_dir / "runs.csv")
    test_reason = "The row-level timer encloses the one held-out forward pass and probability calculation."
    test_total = 0.0
    for run in runs:
        model, seed = run["model"], run["seed"]
        seconds = float(run["test_seconds"])
        test_total += seconds
        # Only the majority rule has a blank seed. Its time is already shared.
        source = "runs.csv:test_seconds" if seed else "The shared evaluation timer includes the majority rule"
        reason = test_reason if seed else "Deterministic training-majority rule, timed in the shared evaluation."
        rows.append(activity(
            part, f"TEST-{model}-{seed or 'majority'}", "Evaluation", model,
            seconds if seed else None, source, reason, active,
            evaluation_rows=test_rows, seed=int(seed) if seed else None,
            test_macro_f1=float(run["test_macro_f1"]), model_family=FAMILIES[model], scaling="data",
            runtime_covered_by=None if seed else f"{part}-EVAL-SHARED", **actual,
        ))

    feature = read_json(data_dir / "feature_cache.json")
    evaluation = read_json(data_dir / "evaluation_runtime.json")
    elapsed = evaluation.get("evaluation_seconds", evaluation.get("elapsed_seconds"))
    for split, record in feature.items():
        rows.append(feature_activity(part, split, record, light, active, actual))

    # The outer timer covers all held-out predictions and the test feature cache.
    # Only the remaining time belongs to shared evaluation and export.
    remaining = max(0.0, elapsed - test_total - feature_time(feature["test"]))
    rows.append(activity(
        part, "EVAL-SHARED", "Evaluation", "Shared evaluation and exports", remaining,
        "evaluation_runtime.json minus the per-model test timers and test cache access",
        "Includes test preprocessing, aggregate metrics, CSV writes and diagnostics within the evaluation cell.",
        active, evaluation_rows=test_rows, scaling="data", **actual,
    ))

    if part == "A":
        rows.extend(previous_extractions(feature))

    # Jupyter provides timings for work without its own per-run timer.
    startup = notebook_seconds(notebook, "impact-startup")
    preparation = notebook_seconds(notebook, "impact-preparation")
    rows.extend([
        activity(part, "STARTUP", "Development", "Notebook start-up", startup, "Notebook execution metadata",
                 "Python imports and model environment setup.", light, scaling="fixed", **actual),
        activity(part, "PREPARE", "Development", "Data and token preparation", preparation, "Notebook execution metadata",
                 "Read source data, fit vocabulary and prepare labels, tensors and any sampling weights.", light,
                 scaling="data", **actual),
    ])
    plot_timer = data_dir / "artefact_runtime.json"
    if plot_timer.is_file():
        artefact_seconds = read_json(plot_timer)["elapsed_seconds"]
        artefact_source = "Notebook artefact timer"
    else:
        artefact_seconds = notebook_seconds(notebook, "impact-plots")
        artefact_source = "Notebook plot-cell execution metadata"
    rows.append(activity(
        part, "PLOTS", "Artefact production", "Figures", artefact_seconds, artefact_source,
        "Render the saved comparison plots. Training checkpoint I/O is already inside the training timers.",
        light, scaling="fixed", **actual,
    ))
    if part == "A":
        rows.append(activity(
            part, "CASES", "Evaluation", "Fusion case selection",
            notebook_seconds(notebook, "impact-cases"),
            "Notebook case-cell execution metadata", "Select and export six qualitative cases.",
            light, scaling="fixed", **actual,
        ))
    return rows


def totals(rows, factor=1):
    """Sum available measurements. Missing unallocated activities are counted separately."""
    active = [row for row in rows if not row.get("excluded")]
    totals = {
        "activities": len(active),
        "timed_activities": sum(row["runtime_seconds"] is not None for row in active),
        "missing_runtime": sum(row["runtime_seconds"] is None and not row.get("runtime_covered_by") for row in active),
        "grouped_runtime": sum(bool(row.get("runtime_covered_by")) for row in active),
        "runtime_seconds": sum(row["runtime_seconds"] or 0 for row in active),
    }
    for key in BOUNDS:
        for unit in ("energy_kwh", "emissions_kgco2e"):
            measure = f"{unit}_{key}"
            totals[measure] = sum((factor if row["scaling"] == "data" else 1) * (row[measure] or 0) for row in active)
    return totals


def group_records(rows, field):
    """Summarise the recorded activities for each value of a ledger field."""
    values = sorted({row[field] for row in rows if not row.get("excluded")})
    return {value: totals([row for row in rows if row[field] == value]) for value in values}


def performance(rows, summary):
    """Compare mean test macro-F1 with total final training cost across seeds."""
    records = []
    for item in summary:
        model = item["model"]
        training = [
            row for row in rows
            if row["model"] == model and row.get("training_activity")
            and row["phase"] in ("Final training", "Part C extension")
        ]
        costs = totals(training)
        f1 = float(item["test_macro_f1_mean"])
        energy, carbon = costs["energy_kwh_central"], costs["emissions_kgco2e_central"]
        records.append({
            "model": model, "display_name": item["display_name"], "seeds": len(training),
            "macro_f1": f1, "energy_kwh": energy, "emissions_kgco2e": carbon,
            "f1_per_kwh": f1 / energy if energy else None,
            "f1_per_kgco2e": f1 / carbon if carbon else None,
        })
    return records


def summarise(rows, model_summary):
    """Separate training runs from supporting activities and scale only variable costs."""
    tracked = [row for row in rows if not row.get("excluded")]
    training = [row for row in tracked if row.get("training_activity")]
    model_counts = {kind: sum(row["run_type"] == kind for row in training) for kind in RUN_TYPES}
    wasted = [
        row for row in tracked
        if row["run_type"] == "failed" or row.get("unreported_exploration")
    ]
    failed = totals(wasted)["energy_kwh_central"]
    budget = totals(training)["energy_kwh_central"]
    return {
        "total": totals(rows),
        "by_stage": {phase: totals([r for r in rows if r["phase"] == phase]) for phase in STAGES},
        "by_family": group_records(rows, "model_family"),
        "training_only_by_family": group_records(training, "model_family"),
        "activity_counts_by_type": {kind: sum(r["run_type"] == kind for r in tracked) for kind in RUN_TYPES},
        "training_counts_by_type": model_counts,
        "training_runs": len(training), "final_training_runs": model_counts["final"],
        "completed_epochs": sum(row.get("epochs_run") or 0 for row in training),
        "wasted_compute_ratio_for_recorded_training": failed / budget if budget else None,
        "scenarios": {str(factor): totals(rows, factor) for factor in (1, 10, 100)},
        "fixed_energy_kwh": totals([r for r in rows if r["scaling"] == "fixed"])["energy_kwh_central"],
        "data_dependent_energy_kwh": totals([r for r in rows if r["scaling"] == "data"])["energy_kwh_central"],
        "performance": performance(rows, model_summary),
    }


def plot_impact(path, part, report):
    """Plot estimated activity emissions, uncertainty and the training trade-off."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = [(name, row) for name, row in report["by_stage"].items() if row["activities"]]
    names = [name for name, _ in stages]
    central = [1000 * row["emissions_kgco2e_central"] for _, row in stages]
    low = [1000 * row["emissions_kgco2e_low"] for _, row in stages]
    high = [1000 * row["emissions_kgco2e_high"] for _, row in stages]
    fig, (workflow, tradeoff) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    # Matplotlib expects distances from the central estimate on each side.
    uncertainty = [
        [value - lower for value, lower in zip(central, low)],
        [upper - value for upper, value in zip(high, central)],
    ]
    workflow.barh(
        names, central, xerr=uncertainty, color="#26776c",
        error_kw={"ecolor": "#334155", "capsize": 3},
    )
    workflow.invert_yaxis()
    workflow.set(title="By workflow stage · low–high power scenarios", xlabel="Estimated emissions (gCO₂e)")
    workflow.grid(axis="x", color="#e2e8f0")
    models = [r for r in report["performance"] if r["seeds"]]
    markers = ("o", "s", "^", "D")
    for index, row in enumerate(models):
        tradeoff.scatter(row["energy_kwh"] * 1000, row["macro_f1"], s=58,
                         marker=markers[index], label=row["display_name"])
    tradeoff.set(title="Final learned models", xlabel="Training energy for three seeds (Wh)",
                 ylabel="Mean test macro-F1")
    tradeoff.grid(color="#e2e8f0")
    tradeoff.legend(frameon=False, fontsize=8)
    for ax in (workflow, tradeoff):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    fig.suptitle(f"Part {part} environmental impact", fontsize=15, weight="bold")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def part_b_current(ledger_path):
    """Convert each impact.py record of the published Part B run to the shared ledger fields.

    Energy is re-estimated from elapsed time with the same power profiles as A and C2,
    so the combined total uses one method. impact.py's measured-utilisation estimate
    stays in results/part_b/environmental/impact_ledger.csv.
    """
    rows = []
    for record in read_rows(ledger_path):
        phase_name, run_type = record["phase"], record["run_type"]
        final = run_type == "final"
        if not final:
            phase = "Development"
        elif phase_name == "training":
            phase = "Final training"
        elif phase_name == "feature_extraction":
            phase = "Evaluation" if record["split"].endswith("test") else "Development"
        elif phase_name == "artefact_production":
            phase = "Artefact production"
        else:
            phase = "Evaluation"
        light = phase_name in ("artefact_production", "error_analysis")
        name = record["experiment"]
        extraction = phase_name == "feature_extraction"
        number = lambda field, kind=float: kind(float(record[field])) if record.get(field) not in ("", None) else None
        rows.append({
            "experiment_id": f"B-{record['id']}", "part": "B", "task": "five-class humanitarian",
            "phase": phase, "run_type": run_type,
            "model": "ResNet18 feature extraction" if extraction else name,
            "model_family": "Frozen ResNet18" if extraction else PART_B_FAMILIES.get(name, "Reports and figures"),
            "seed": number("seed", int), "registered_utc": record["started_utc"],
            "training_rows": number("sample_count", int) if phase_name == "training" else None,
            "evaluation_rows": number("sample_count", int) if phase_name != "training" else None,
            "dataset_fraction": number("dataset_fraction"), "batch_size": number("batch_size", int),
            "epochs_run": number("completed_epochs", int) if phase_name == "training" else None,
            "selected_epoch": number("selected_epoch", int),
            "hardware": PART_B_HARDWARE, "ram_gib": 3.87,
            "power_profile": "cpu_light" if light else "cpu_active",
            "runtime_seconds": float(record["runtime_s"]),
            "runtime_source": "part-b/impact.py run timer for the whole command step",
            "validation_macro_f1": number("validation_macro_f1"), "test_macro_f1": number("test_macro_f1"),
            "status": record["status"],
            "cache_reuse": "Frozen ResNet18 features" if record.get("cache_reused") == "True" else "None",
            "reason": "Published Part B run." if final else "Smoke test of the Part B pipeline before the final run.",
            "training_activity": phase_name == "training", "unreported_exploration": False,
            "scaling": "fixed" if light else "data",
        })
    return rows


def part_b_report(assumptions):
    """Estimate Part B with the shared method. Return None when its results are absent."""
    ledger = PART_B_DIR / "environmental" / "impact_ledger.csv"
    history = CONFIG_DIR / "part_b_history.json"
    if not ledger.is_file() or not history.is_file():
        return None
    evidence = read_json(history) + part_b_current(ledger)
    ids = [row["experiment_id"] for row in evidence]
    if len(ids) != len(set(ids)) or any(row["part"] != "B" for row in evidence):
        raise ValueError("Part B history has a duplicate ID or a row from another part")
    rows = [estimate(row, assumptions) for row in evidence]
    summary = [{"model": name, "display_name": PART_B_NAMES[name],
                "test_macro_f1_mean": row["macro_f1_mean"]}
               for row in read_rows(PART_B_DIR / "mean_std.csv") for name in [row["experiment"]]]
    return rows, summarise(rows, summary)


def main():
    """Refresh the data for each notebook available in this checkout."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name, directory, _ in PARTS.values():
        parser.add_argument(
            f"--{directory.replace('_', '-')}-notebook", type=Path,
            help=f"Read execution times from this copy of {name}. The result directory is unchanged.",
        )
    parser.add_argument("--update-notebooks", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.update_notebooks:
        print(
            "--update-notebooks is deprecated. Only CSV, JSON and figure files are refreshed.",
            file=sys.stderr,
        )

    assumptions = read_json(CONFIG_DIR / "assumptions.json")
    all_rows = []
    for part, (name, directory, test_rows) in PARTS.items():
        data_dir = ROOT / "results" / directory
        supplied_path = getattr(options, f"{directory}_notebook")
        path = supplied_path or ROOT / name
        if not path.is_file():
            if supplied_path:
                parser.error(f"Cannot read notebook at {path}")
            # The standalone Part A branch has no Part C2 notebook.
            continue
        evidence = read_json(CONFIG_DIR / f"{directory}_history.json")
        if any(row["part"] != part for row in evidence):
            raise ValueError(f"Wrong part in the {directory} history")
        evidence.extend(current_evidence(part, path, data_dir, test_rows))
        ids = [row["experiment_id"] for row in evidence]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate experiment ID in Part {part}")
        rows = [estimate(row, assumptions) for row in evidence]
        report = summarise(rows, read_rows(data_dir / "summary.csv"))
        output = data_dir / "environmental"
        output.mkdir(exist_ok=True)
        write_rows(output / "run_log.csv", rows, LEDGER_FIELDS)
        write_json(output / "summary.json", report)
        plot_impact(output / "impact.png", part, report)
        all_rows.extend(rows)
        print(f"Part {part}: {len(rows)} records, {report['total']['energy_kwh_central']:.4f} estimated kWh.")

    part_b = part_b_report(assumptions)
    if part_b is not None:
        rows, report = part_b
        output = PART_B_DIR / "environmental"
        write_rows(output / "run_log.csv", rows, LEDGER_FIELDS)
        write_json(output / "summary.json", report)
        plot_impact(output / "impact.png", "B", report)
        all_rows.extend(rows)
        print(f"Part B: {len(rows)} records, {report['total']['energy_kwh_central']:.4f} estimated kWh.")

    parts = {row["part"] for row in all_rows}
    if set(PARTS) <= parts:
        named = " and ".join(sorted(parts)) if len(parts) == 2 else "A, B and C2"
        write_json(CONFIG_DIR / "combined_totals.json", {
            "scope": f"Parts {named} recorded activity." + ("" if "B" in parts else " Excludes Part B."),
            "carbon_intensity_g_per_kwh": assumptions["carbon_intensity_g_per_kwh"],
            "total": totals(all_rows),
            "by_stage": {phase: totals([r for r in all_rows if r["phase"] == phase]) for phase in STAGES},
            "by_part": group_records(all_rows, "part"),
            "scenarios": {str(factor): totals(all_rows, factor) for factor in (1, 10, 100)},
        })


if __name__ == "__main__":
    main()
