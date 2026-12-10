"""Rebuild the Part A and C2 environmental reports from saved experiment evidence."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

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
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, rows, fields):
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
        energy = seconds * power_watts(profile[bound]) / 3_600_000 if known else None
        result[f"energy_kwh_{bound}"] = energy
        result[f"emissions_kgco2e_{bound}"] = energy * factor / 1000 if known else None
    return result


def notebook_seconds(notebook, condition):
    """Recover active cell time from the originally executed notebook."""
    times = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code" or not condition("".join(cell["source"])):
            continue
        clocks = cell.get("metadata", {}).get("execution", {})
        if "iopub.status.idle" in clocks and "iopub.execute_input" in clocks:
            start = datetime.fromisoformat(clocks["iopub.execute_input"].replace("Z", "+00:00"))
            end = datetime.fromisoformat(clocks["iopub.status.idle"].replace("Z", "+00:00"))
            times.append((end - start).total_seconds())
    return sum(times) if times else None


def activity(part, suffix, phase, model, seconds, source, reason, profile, **details):
    return {
        "experiment_id": f"{part}-{suffix}", "part": part, "phase": phase,
        "run_type": "debug" if phase == "Development" else "final",
        "model": model, "model_family": details.pop("model_family", model),
        "runtime_seconds": seconds, "runtime_source": source, "reason": reason,
        "power_profile": profile, "status": "completed", **details,
    }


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
    tokenised = "The row-level timer encloses the one held-out forward pass and probability calculation."
    test_total = 0.0
    for run in runs:
        model, seed = run["model"], run["seed"]
        seconds = float(run["test_seconds"])
        test_total += seconds
        rows.append(activity(
            part, f"TEST-{model}-{seed or 'majority'}", "Evaluation", model,
            seconds if seed else None, "runs.csv:test_seconds" if seed else "The shared evaluation timer includes the majority rule",
            tokenised if seed else "Deterministic training-majority rule, timed in the shared evaluation.", active,
            evaluation_rows=test_rows, seed=int(seed) if seed else None,
            test_macro_f1=float(run["test_macro_f1"]), model_family=FAMILIES[model], scaling="data",
            **({} if seed else {"runtime_covered_by": f"{part}-EVAL-SHARED"}), **actual,
        ))

    feature = read_json(data_dir / "feature_cache.json")
    feature_time = lambda record: record.get("session_seconds", record.get("elapsed_seconds"))
    evaluation = read_json(data_dir / "evaluation_runtime.json")
    elapsed = evaluation.get("evaluation_seconds", evaluation.get("elapsed_seconds"))
    for split, record in feature.items():
        rows.append(activity(
            part, f"CACHE-{split}", "Evaluation" if split == "test" else "Development",
            "ResNet18 cache access", feature_time(record), "feature_cache.json",
            "Read, match or regroup frozen features for the current split.", light,
            evaluation_rows=record["rows"], scaling="data", cache_reuse="Part A frozen features",
            model_family="Frozen ResNet18", **actual,
        ))

    remaining = max(0.0, elapsed - test_total - feature_time(feature["test"]))
    rows.append(activity(
        part, "EVAL-SHARED", "Evaluation", "Shared evaluation and exports", remaining,
        "evaluation_runtime.json minus the per-model test timers and test cache access",
        "Includes test preprocessing, aggregate metrics, CSV writes and diagnostics within the evaluation cell.",
        active, evaluation_rows=test_rows, scaling="data", **actual,
    ))

    if part == "A":
        original = sum(row["original_extraction_seconds"] for row in feature.values())
        rows.append(activity(
            part, "CACHED-FEATURE-EXTRACTION", "Development", "ResNet18 feature extraction", original,
            "feature_cache.json:original_extraction_seconds; confirmed in Beachcomber GPU log",
            "One-off extraction on the RTX 4090. Both Parts A and C2 reused these frozen features.",
            "gpu_active", evaluation_rows=sum(row["rows"] for row in feature.values()),
            scaling="data", model_family="Frozen ResNet18",
        ))

    startup = notebook_seconds(notebook, lambda s: s.startswith("import html"))
    preparation = notebook_seconds(notebook, lambda s: (
        s.startswith("def read_split") or s.startswith("# Shared tweet preprocessing") or
        s.startswith("# Reuse the Part A tokenisation") or s.startswith("# Each event receives")
    ))
    rows.extend([
        activity(part, "STARTUP", "Development", "Notebook start-up", startup, "Notebook execution metadata",
                 "Python imports and model environment setup.", light, scaling="fixed", **actual),
        activity(part, "PREPARE", "Development", "Data and token preparation", preparation, "Notebook execution metadata",
                 "Read source data, fit vocabulary and prepare labels, tensors and any sampling weights.", light,
                 scaling="data", **actual),
    ])
    future_timer = data_dir / "artefact_runtime.json"
    if future_timer.is_file():
        artefact_seconds = read_json(future_timer)["elapsed_seconds"]
        artefact_source = "Notebook artefact timer"
    else:
        artefact_seconds = notebook_seconds(notebook, lambda s: "fig, axes = plt.subplots(2, 3" in s)
        artefact_source = "Notebook plot-cell execution metadata"
    rows.append(activity(
        part, "PLOTS", "Artefact production", "Figures", artefact_seconds, artefact_source,
        "Render the saved comparison plots. Training checkpoint I/O is already inside the training timers.",
        light, scaling="fixed", **actual,
    ))
    if part == "A":
        rows.append(activity(
            part, "CASES", "Evaluation", "Fusion case selection",
            notebook_seconds(notebook, lambda s: s.startswith("def choose_examples")),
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
    return {value: totals([row for row in rows if row[field] == value])
            for value in sorted({row[field] for row in rows if not row.get("excluded")})}


def performance(rows, summary):
    records = []
    for item in summary:
        model = item["model"]
        training = [row for row in rows if row["model"] == model and row.get("training_activity") and
                    row["phase"] in ("Final training", "Part C extension")]
        t = totals(training)
        f1 = float(item["test_macro_f1_mean"])
        energy, carbon = t["energy_kwh_central"], t["emissions_kgco2e_central"]
        records.append({
            "model": model, "display_name": item["display_name"], "seeds": len(training),
            "macro_f1": f1, "energy_kwh": energy, "emissions_kgco2e": carbon,
            "f1_per_kwh": f1 / energy if energy else None,
            "f1_per_kgco2e": f1 / carbon if carbon else None,
        })
    return records


def summarise(rows, model_summary):
    tracked = [row for row in rows if not row.get("excluded")]
    training = [row for row in tracked if row.get("training_activity")]
    model_counts = {kind: sum(row["run_type"] == kind for row in training) for kind in RUN_TYPES}
    failed = totals([row for row in tracked if row["run_type"] == "failed"
                     or row.get("unreported_exploration")])["energy_kwh_central"]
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
    workflow.barh(names, central, xerr=[[x - l for x, l in zip(central, low)],
                                         [h - x for h, x in zip(high, central)]],
                  color="#26776c", error_kw={"ecolor": "#334155", "capsize": 3})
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


def stage_table(report):
    lines = [
        "| Stage | Activities | Timed seconds | Estimated kWh | Estimated kgCO₂e | Energy share |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    total = report["total"]
    for name, row in [*report["by_stage"].items(), ("Total", total)]:
        share = row["energy_kwh_central"] / total["energy_kwh_central"]
        lines.append(
            f"| {name} | {row['activities']} | {row['runtime_seconds']:.1f} | "
            f"{row['energy_kwh_central']:.5f} | {row['emissions_kgco2e_central']:.6f} | {share:.1%} |"
        )
    return "\n".join(lines)


def family_table(report):
    lines = [
        "| Model family | Training runs | Training kWh | All attributed kWh | All attributed kgCO₂e |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, row in report["training_only_by_family"].items():
        attributed = report["by_family"][name]
        lines.append(
            f"| {name} | {row['activities']} | {row['energy_kwh_central']:.5f} | "
            f"{attributed['energy_kwh_central']:.5f} | {attributed['emissions_kgco2e_central']:.6f} |"
        )
    return "\n".join(lines)


def performance_table(report):
    lines = [
        "| Final model | Seeds | Test macro-F1 | Training kWh | Training kgCO₂e | F1/kWh | F1/kgCO₂e |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["performance"]:
        efficiency = f"{row['f1_per_kwh']:,.0f} | {row['f1_per_kgco2e']:,.0f}" if row["seeds"] else "— | —"
        lines.append(
            f"| {row['display_name']} | {row['seeds']} | {row['macro_f1']:.4f} | "
            f"{row['energy_kwh']:.5f} | {row['emissions_kgco2e']:.6f} | {efficiency} |"
        )
    return "\n".join(lines)


def scenario_table(report):
    lines = [
        "| Dataset scale | Approx. replay | Estimated kWh | Estimated kgCO₂e |",
        "| --- | --- | ---: | ---: |",
    ]
    for factor, row in report["scenarios"].items():
        label = "Recorded activity" if factor == "1" else "Same runs and completed epochs"
        lines.append(
            f"| {factor}× | {label} | {row['energy_kwh_central']:.5f} "
            f"({row['energy_kwh_low']:.5f}–{row['energy_kwh_high']:.5f}) | "
            f"{row['emissions_kgco2e_central']:.6f} |"
        )
    return "\n".join(lines)


def report_markdown(part, directory, report, assumptions):
    total = report["total"]
    records = report["activity_counts_by_type"]
    stage = max(report["by_stage"], key=lambda key: report["by_stage"][key]["energy_kwh_central"])
    power_names = {
        "cpu_active": "Mac active", "cpu_light": "Mac light",
        "gpu_active": "UCL GPU active", "gpu_light": "UCL GPU light",
    }
    powers = [
        "| Assumed profile | Low W | Central W | High W |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, name in power_names.items():
        if part == "C2" and key.startswith("gpu"):
            continue
        values = [f"{power_watts(assumptions['profiles'][key][bound]):.1f}" for bound in BOUNDS]
        powers.append(f"| {name} | " + " | ".join(values) + " |")

    if part == "A":
        tuned = next(row for row in report["performance"] if row["model"] == "fusion_bilstm")
        baseline = next(row for row in report["performance"] if row["model"] == "image_only")
        marginal = (tuned["emissions_kgco2e"] - baseline["emissions_kgco2e"]) / (tuned["macro_f1"] - baseline["macro_f1"])
        details = {
            "boundary": "Part A includes CPU development checks, the earlier Beachcomber GPU benchmark, the GPU tuning sweep, the final CPU comparison, evaluation and recorded artefact work. The RTX 4090 image extraction is charged here once. Part C2 reused the vectors. The CPU runs used an Apple M1 Pro with 16 GiB RAM. The Beachcomber host CPU model and facility overhead were unrecorded.",
            "work": "The exploratory block includes six earlier GPU benchmark seeds and 87 tuning runs. Two CPU image-extraction checks hit the 120-second notebook timeout. Those durations are floors. The CUDA smoke test also exercised checkpoint resumption. Rounded sub-second GPU and CPU smoke times remain blank where the console lacked adequate precision.",
            "performance": f"The cached image head has high incremental efficiency. BiLSTM fusion raised macro-F1 from {baseline['macro_f1']:.4f} to {tuned['macro_f1']:.4f}, at about {marginal * 10:.2f} gCO₂e per additional 0.01 macro-F1. It used less training energy than TextCNN fusion. Earlier GPU tuning raised text accuracy from 82.16% to 82.79%, while the tuned image head’s accuracy fell from 82.20% to 81.64%.",
            "mitigation": "Caching frozen image features avoided repeated image decoding and backbone inference for the image model, both fusion models and the tuning sweep. Keep development smoke tests small and stage the images before using the reserved GPU. The timed-out local feature checks show how a subset smoke test and local cache can prevent repeating I/O-heavy work. Validation early stopping and resumable checkpoints reduced repeated training while preserving the three required seeds.",
        }
    else:
        image = next(row for row in report["performance"] if row["model"] == "image_only")
        uniform = next(row for row in report["performance"] if row["model"] == "fusion_uniform")
        balanced = next(row for row in report["performance"] if row["model"] == "fusion_balanced")
        details = {
            "boundary": "C2 covers the event-held-out preflight and cache checks, fresh CPU training, California checkpoint selection, Mexico evaluation and saved plots. Runs used an Apple M1 Pro with 16 GiB RAM. Only C2 cache access and regrouping are assigned here. The original GPU extraction is assigned once to Part A because it produced the vectors reused in this extension.",
            "work": "The 12 learned runs cover text only, image only, uniform fusion and event-balanced fusion at seeds 0, 1 and 2. The notebook name error and later VS Code checkpoint mismatch occurred before training. The VS Code record times only the failed checkpoint check. The two cache probes have no separate timer. A short rerun verified the corrected checkpoint guard without training.",
            "performance": f"The image-only head reached {image['macro_f1']:.4f} macro-F1 with the lowest incremental training energy. Uniform fusion reached {uniform['macro_f1']:.4f} and event-balanced fusion reached {balanced['macro_f1']:.4f}. Both fusion runs consumed more energy than image only, so image only dominates on the observed mean macro-F1 and incremental training energy. The macro-F1 differences are small relative to the spread across seeds. Balancing used less energy than uniform fusion because its validation scores stopped improving earlier.",
            "mitigation": "Remapping frozen Part A features by image ID and path avoided a fresh ResNet18 pass. Persisting the source-event draw counts made the sampling comparison auditable without another fit. The checkpoint compatibility check now runs before new logs are written and catches a thread-count mismatch before a failed rerun can overwrite completed records. Keeping California-only early stopping and the same epoch draw budget preserved the validity of the intervention.",
        }

    report_dir = f"results/{directory}/environmental"
    combined_link = " The [combined A and C2 subtotal](environmental/combined_totals.json) is also available." if part == "C2" else ""
    return f"""## Environmental Impact of Model Development

### Boundary and method

{details['boundary']} The boundary excludes data transfer, unobserved reservation waiting, embodied hardware, displays, commuting and ordinary writing. It covers only the available A and C2 records.

Estimated kWh equals elapsed hours multiplied by facility watts, divided by 1,000. Facility watts combine CPU and GPU power at assumed utilisation plus memory power, then apply PUE. These are engineering scenarios. No power was metered. Both locations are assumed to use UK electricity. The 2026 DESNZ annual generation factor is {assumptions['carbon_intensity_g_per_kwh']:.2f} gCO₂e/kWh, excluding network losses. [DESNZ methodology]({assumptions['carbon_methodology_url']})

{chr(10).join(powers)}

The [assumptions file](environmental/assumptions.json) lists power, utilisation and PUE. The 450 W GPU input is NVIDIA’s board rating. [NVIDIA RTX 4090 specifications]({assumptions['gpu_specification_url']})

### Computational activity

The ledger contains {records['debug']} debug, {records['exploratory']} exploratory, {records['final']} final and {records['failed']} failed activities. Its {report['training_runs']} training runs, including {report['final_training_runs']} final runs, completed {report['completed_epochs']:,} epochs. Timed activity totals {total['runtime_seconds']/60:.1f} minutes. Duration is unknown for {total['missing_runtime']} records and grouped for {total['grouped_runtime']}.

{details['work']} Historical rows retain their evidence sources. Unknown durations remain blank and outside the subtotal.

### Energy and emissions results

The recorded estimate is **{total['energy_kwh_central']:.4f} kWh** and **{total['emissions_kgco2e_central']:.5f} kgCO₂e**. The power range is {total['energy_kwh_low']:.4f}–{total['energy_kwh_high']:.4f} kWh or {total['emissions_kgco2e_low']:.5f}–{total['emissions_kgco2e_high']:.5f} kgCO₂e. {stage} contributes the most energy. Only power and PUE vary in the range.

{stage_table(report)}

{family_table(report)}

![Estimated emissions by workflow stage and final model performance versus training energy]({report_dir}/impact.png)

### Relationship with model performance

{details['performance']} Energy sums the three seeds, and test macro-F1 averages them. Workflow totals include shared extraction and evaluation. The majority rule has no training efficiency.

{performance_table(report)}

### Scaling analysis

The scenarios keep hardware, batch size, epochs, seeds and search breadth fixed. Dataset growth scales tokenisation, image processing, training and predictions. Start-up and plotting stay fixed. At 1×, {report['fixed_energy_kwh']:.5f} kWh is fixed and {report['data_dependent_energy_kwh']:.5f} kWh is data-dependent. More seeds or configurations multiply the training cost. The frozen vectors alone grow from 26 MB to 260 MB and 2.6 GB, before storage overhead. A 100× run could need a different cache strategy.

{scenario_table(report)}

### Mitigation and reflection

{details['mitigation']} The recorded wasted-compute ratio is **{report['wasted_compute_ratio_for_recorded_training']:.1%}**. Its numerator covers timed failures and identified unreported exploration. Untimed failures and undocumented work make it a partial measure. See the [experiment ledger]({report_dir}/run_log.csv) and [numeric summary]({report_dir}/summary.json).{combined_link}
"""


def add_reports(path, report):
    """Update one tagged Markdown cell and leave executed model outputs untouched."""
    import nbformat

    notebook = nbformat.read(path, as_version=4)
    tags = {"tags": ["environmental-impact"]}
    cells = [cell for cell in notebook.cells if "environmental-impact" in cell.metadata.get("tags", [])]
    if len(cells) > 1:
        raise ValueError(f"More than one environmental report cell in {path}")
    if cells:
        cells[0].source = report
    else:
        notebook.cells.append(nbformat.v4.new_markdown_cell(report, metadata=tags))
    nbformat.validate(notebook)
    nbformat.write(notebook, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-notebooks", action="store_true", help="Refresh the report cells from the saved logs.")
    options = parser.parse_args()
    assumptions = read_json(CONFIG_DIR / "assumptions.json")
    all_rows = []
    for part, (name, directory, test_rows) in PARTS.items():
        data_dir = ROOT / "results" / directory
        path = ROOT / name
        if not path.is_file():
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
        if options.update_notebooks:
            add_reports(path, report_markdown(part, directory, report, assumptions))
        all_rows.extend(rows)
        print(f"Part {part}: {len(rows)} records, {report['total']['energy_kwh_central']:.4f} estimated kWh.")

    if {row["part"] for row in all_rows} == set(PARTS):
        write_json(CONFIG_DIR / "combined_totals.json", {
            "scope": "Parts A and C2 recorded activity. Excludes Part B.",
            "carbon_intensity_g_per_kwh": assumptions["carbon_intensity_g_per_kwh"],
            "total": totals(all_rows),
            "by_stage": {phase: totals([r for r in all_rows if r["phase"] == phase]) for phase in STAGES},
            "by_part": group_records(all_rows, "part"),
            "scenarios": {str(factor): totals(all_rows, factor) for factor in (1, 10, 100)},
        })


if __name__ == "__main__":
    main()
