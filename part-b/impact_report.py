"""Summarise the local experiment ledger and project larger data sizes."""

from collections import defaultdict
from statistics import mean

from impact import Run, read_logs, write_csv, write_json


def number(record, field):
    return record.get(field) or 0


def total(records, field):
    return sum(number(record, field) for record in records)


def stage(record):
    phase = record["phase"]
    if phase in ("feature_extraction", "artefact_production"):
        return phase
    if phase in ("evaluation", "validation_selection", "error_analysis"):
        return "evaluation"
    return "final_training" if record["run_type"] == "final" else "development"


def totals_by(records, key):
    groups = defaultdict(list)
    for record in records:
        groups[key(record)].append(record)
    overall = total(records, "energy_kwh")
    rows = []
    for name, group in [*groups.items(), ("TOTAL", records)]:
        energy = total(group, "energy_kwh")
        rows.append(
            {
                "group": name,
                "runs": len(group),
                "completed_epochs": total(group, "completed_epochs"),
                "runtime_s": total(group, "runtime_s"),
                "energy_kwh": energy,
                "energy_low_kwh": total(group, "energy_low_kwh"),
                "energy_high_kwh": total(group, "energy_high_kwh"),
                "emissions_kgco2e": total(group, "emissions_kgco2e"),
                "emissions_low_kgco2e": total(group, "emissions_low_kgco2e"),
                "emissions_high_kgco2e": total(group, "emissions_high_kgco2e"),
                "energy_share": energy / overall if overall else 0,
            }
        )
    return rows


def scenarios(records):
    rows = []
    for factor in (1, 10, 100):
        fixed, scaled = 0, 0
        energy_low, energy_high = 0, 0
        emissions, emissions_low, emissions_high = 0, 0, 0
        for record in records:
            duration = number(record, "runtime_s")
            fixed_share = number(record, "fixed_runtime_s") / duration if duration else 1
            if record["phase"] == "artefact_production":
                fixed_share = 1
            multiplier = fixed_share + factor * (1 - fixed_share)
            energy = number(record, "energy_kwh")
            fixed += energy * fixed_share
            scaled += factor * energy * (1 - fixed_share)
            energy_low += number(record, "energy_low_kwh") * multiplier
            energy_high += number(record, "energy_high_kwh") * multiplier
            emissions += number(record, "emissions_kgco2e") * multiplier
            emissions_low += number(record, "emissions_low_kgco2e") * multiplier
            emissions_high += number(record, "emissions_high_kgco2e") * multiplier
        rows.append(
            {
                "dataset_scale": factor,
                "recorded_run_count": len(records),
                "fixed_energy_kwh": fixed,
                "data_dependent_energy_kwh": scaled,
                "energy_kwh": fixed + scaled,
                "energy_low_kwh": energy_low,
                "energy_high_kwh": energy_high,
                "emissions_kgco2e": emissions,
                "emissions_low_kgco2e": emissions_low,
                "emissions_high_kgco2e": emissions_high,
                "assumption": "Same run count, epochs, batch sizes, hardware, power averages and grid factors. "
                "Assign energy to fixed/runtime segments in proportion to wall time.",
            }
        )
    return rows


def comparisons(records):
    """Compare each classifier with ordinary fusion using recorded training and evaluation costs."""
    by_id = {record["id"]: record for record in records}
    evaluated = {}
    for e in records:
        if e["phase"] == "evaluation" and e.get("test_macro_f1") is not None:
            evaluated[e["experiment"], e["seed"]] = e
    grouped = defaultdict(list)
    for (name, _), record in evaluated.items():
        related = [by_id[run_id] for run_id in record["training_run_ids"]]
        energy = total(related + [record], "energy_kwh")
        emissions = total(related + [record], "emissions_kgco2e")
        grouped[name].append((record["part"], record["test_macro_f1"], energy, emissions))
    rows = {}
    for name, entries in grouped.items():
        score = mean(entry[1] for entry in entries)
        energy = mean(entry[2] for entry in entries)
        emissions = mean(entry[3] for entry in entries)
        rows[name] = {
            "experiment": name,
            "part": entries[0][0],
            "seeds_evaluated": len(entries),
            "test_macro_f1_mean": score,
            "average_training_and_eval_kwh": energy,
            "average_training_and_eval_kgco2e": emissions,
            "macro_f1_per_kwh": score / energy if energy else None,
            "macro_f1_per_kgco2e": score / emissions if emissions else None,
        }
    for name, row in rows.items():
        base_name = "b-fusion-ce"
        if name != base_name and base_name in rows:
            baseline = rows[base_name]
            difference = row["test_macro_f1_mean"] - baseline["test_macro_f1_mean"]
            carbon = (
                row["average_training_and_eval_kgco2e"]
                - baseline["average_training_and_eval_kgco2e"]
            )
            row.update(
                baseline=base_name,
                macro_f1_change=difference,
                kgco2e_change=carbon,
                marginal_kgco2e_per_macro_f1=carbon / difference if difference > 0 else None,
                environmentally_dominated=difference <= 0
                and row["average_training_and_eval_kwh"]
                > baseline["average_training_and_eval_kwh"],
            )
    return list(rows.values())


def plots(destination, groups, scaled, models):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    rows = [row for row in groups if row["group"] != "TOTAL"]
    ax.barh(
        [row["group"].replace("_", " ").title() for row in rows],
        [row["energy_kwh"] for row in rows],
        color="#2C6D85",
    )
    ax.invert_yaxis()
    ax.set(title="Electricity by workflow stage", xlabel="Estimated energy (kWh)")
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(destination / "energy_by_stage.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    names = [f"{row['dataset_scale']}×" for row in scaled]
    fixed = [row["fixed_energy_kwh"] for row in scaled]
    ax.bar(names, fixed, label="Fixed", color="#D29553")
    ax.bar(
        names,
        [row["data_dependent_energy_kwh"] for row in scaled],
        bottom=fixed,
        label="Data-dependent",
        color="#2C6D85",
    )
    ax.set(
        title="Electricity at different dataset sizes",
        xlabel="Dataset size multiplier",
        ylabel="Estimated energy (kWh)",
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(destination / "scaling.png", dpi=180)
    plt.close(fig)

    if models:
        fig, axes = plt.subplots(
            len({row["part"] for row in models}),
            squeeze=False,
            figsize=(9, 4 * len({row["part"] for row in models})),
            layout="constrained",
        )
        for ax, part in zip(axes[:, 0], sorted({row["part"] for row in models})):
            for row in (row for row in models if row["part"] == part):
                ax.scatter(
                    row["average_training_and_eval_kwh"],
                    row["test_macro_f1_mean"],
                    label=row["experiment"],
                )
            ax.set(
                title=f"Part {part}",
                xlabel="Mean training and evaluation energy per seed (kWh)",
                ylabel="Mean test macro-F1",
            )
            ax.grid(alpha=0.2)
            ax.legend(frameon=False, fontsize="small", loc="best")
        fig.savefig(destination / "energy_and_macro_f1.png", dpi=180)
        plt.close(fig)


def generate(args):
    existing = read_logs(args.output, include_smoke=True)
    finished = [item for item in existing if item["status"] != "running"]
    if not finished:
        raise ValueError("No completed run measurements found.")
    destination = args.output / "impact"
    destination.mkdir(parents=True, exist_ok=True)
    # Plot generation is fixed work. This report's own energy is included in the tables below.
    with Run(args, "impact-report", "A/B/C", "artefact_production", None) as run:
        run.record["source_run_count"] = len(existing)
        plots(
            destination, totals_by(finished, stage), scenarios(finished), comparisons(finished)
        )

    ledger = read_logs(args.output, include_smoke=True)
    finished = [item for item in ledger if item["status"] != "running"]
    write_csv(args.output / "experiment_log.csv", ledger)
    write_csv(destination / "by_stage.csv", totals_by(finished, stage))
    write_csv(destination / "by_phase.csv", totals_by(finished, lambda x: x["phase"]))
    write_csv(destination / "by_model.csv", totals_by(finished, lambda x: x["experiment"]))
    write_csv(destination / "by_run_type.csv", totals_by(finished, lambda x: x["run_type"]))
    write_csv(destination / "scenarios_1x_10x_100x.csv", scenarios(finished))
    write_csv(destination / "performance_and_energy.csv", comparisons(finished))
    training = [row for row in finished if row["phase"] == "training"]
    failed = total([row for row in training if row["run_type"] == "failed"], "energy_kwh")
    energy = total(training, "energy_kwh")
    write_json(
        destination / "coverage.json",
        {
            "candidate_runs": len(ledger),
            "running_or_unfinalized_runs": [
                row["id"] for row in ledger if row["status"] == "running"
            ],
            "external_runs_require_manual_inclusion": True,
            "wasted_compute_ratio_recorded_failed_training": (
                failed / energy if energy else None
            ),
            "wasted_compute_note": "Numerator includes recorded failed training only. Add any reconstructed "
            "unreported exploratory training energy to the numerator and denominator.",
            "comparison_exclusions": "Shared feature extraction, failed runs and tuning are in group totals. "
            "Model efficiency comparisons include linked training and evaluation only.",
            "plot_coverage": "Plots use the ledger before creating this report. Tables also include the plot run.",
        },
    )
    print(f"Impact report data: {destination}", flush=True)
