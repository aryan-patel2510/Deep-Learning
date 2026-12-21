"""Run feature extraction, training, evaluation or impact reporting from the command line."""

import argparse
import math
import multiprocessing
import os
from pathlib import Path

# cuBLAS requires this configuration for deterministic CUDA paths.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import psutil
import torch
from torch.utils.data import DataLoader

import data
from engine import SEEDS, fit
from evaluation import evaluate
from impact import (
    GRID_FACTOR,
    GRID_SOURCE,
    Run,
    add_energy_arguments,
    atomic_path,
    cpu_name,
    read_logs,
    write_csv,
)
from models import EXPERIMENTS, SUITES

HERE = Path(__file__).resolve().parent


def arguments():
    """Validate training, evaluation and energy settings before starting a run."""
    parser = argparse.ArgumentParser(
        description="CrisisMMD coursework experiments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "experiment", choices=[*SUITES, *EXPERIMENTS, "cache", "impact-report", "list"]
    )
    parser.add_argument("--stage", choices=("train", "evaluate"), default="train")
    parser.add_argument("--dataset", type=Path, default=HERE.parent / "datasets")
    parser.add_argument("--output", type=Path, default=HERE / "runs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--class-weight-power", type=float, default=1.0)
    # Retain the option used by the recorded commands.
    parser.add_argument("--cache-part", choices=("B",), default="B")
    parser.add_argument("--cache-mode", choices=("train-dev", "test"), default="train-dev")
    parser.add_argument("--trial", help="Exploratory checkpoint namespace.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--seed", type=int, choices=SEEDS, help="Train one seed instead of all three."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny subset, one epoch, seed 0, evaluation on dev.",
    )
    parser.add_argument(
        "--run-type", choices=("debug", "exploratory", "final"), default="final"
    )
    parser.add_argument("--purpose", default="")
    parser.add_argument("--rerun-reason", default="")
    add_energy_arguments(parser)
    args = parser.parse_args()
    positive = (args.epochs, args.batch_size, args.lr, args.threads, args.patience)
    if args.trial and (
        args.run_type != "exploratory"
        or args.smoke
        or not args.trial.replace("-", "").replace("_", "").isalnum()
    ):
        parser.error(
            "--trial only accepts an alphanumeric exploratory name, with optional - or _."
        )
    if not 1 <= args.epochs <= 20 or not all(math.isfinite(x) and x > 0 for x in positive):
        parser.error(
            "Use 1–20 epochs and positive batch size, learning rate, patience and threads."
        )
    if (
        not all(
            math.isfinite(x) and x >= 0
            for x in (args.cpu_w, args.gpu_w, args.ram_w, args.grid_intensity)
        )
        or not math.isfinite(args.pue)
        or args.pue < 1
        or not all(
            0 <= x <= 1
            for x in (args.gpu_util_fallback, args.energy_uncertainty, args.grid_uncertainty)
        )
        or args.grid_source == ""
    ):
        parser.error("Invalid environmental estimate inputs.")
    if args.grid_intensity != GRID_FACTOR and args.grid_source == GRID_SOURCE:
        parser.error("Supply --grid-source when changing --grid-intensity.")
    if not 0 < args.class_weight_power <= 1:
        parser.error("--class-weight-power must be greater than zero and at most one.")
    if args.cache_mode == "test" and (
        args.experiment != "cache" or args.smoke or args.run_type != "final"
    ):
        parser.error("Test image extraction is available only for formal evaluation.")
    if args.run_type == "final" and not args.smoke and args.patience != 3:
        parser.error("Coursework final runs require early-stopping patience 3.")
    if args.stage == "evaluate" and args.seed is not None:
        parser.error("Evaluation reads all final seeds, or seed 0 under --smoke.")
    if args.smoke and args.seed not in (None, 0):
        parser.error("Smoke tests use seed 0.")
    args.dataset = args.dataset.resolve()
    args.output = args.output.resolve()
    if args.smoke:
        args.output = args.output / "smoke"
        args.epochs, args.run_type = 1, "debug"
    return args


def setup(args):
    """Resolve the device and separate the short check from the full experiment."""
    use_cuda = (
        args.experiment != "impact-report"
        and args.device != "cpu"
        and torch.cuda.is_available()
    )
    if args.device == "cuda" and not use_cuda:
        raise RuntimeError(
            "CUDA is unavailable for this Python installation. Use --device cpu or a CUDA build."
        )
    args.device = torch.device("cuda:0" if use_cuda else "cpu")
    args.gpu_index = None
    gpu_name = None
    if use_cuda and args.experiment != "impact-report":
        gpu_name = torch.cuda.get_device_name(args.device)
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",", 1)[0].strip()
        args.gpu_index = visible or "0"
    args.logical_cpus = psutil.cpu_count() or 1
    args.hardware = {
        "device": str(args.device),
        "cpu": cpu_name(),
        "logical_cpu_count": args.logical_cpus,
        "cpu_threads_for_torch": args.threads,
        "gpu": gpu_name,
        "gpu_count_used": int(gpu_name is not None),
        "ram_gib": round(psutil.virtual_memory().total / 2**30, 2),
        "python": os.sys.version.split()[0],
        "torch": torch.__version__,
        "psutil": psutil.__version__,
    }
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def build_cache(args, path):
    """Cache frozen features after checking that the stored rows belong to this split."""
    paths = data.cache_paths(args.dataset, args.smoke, args.cache_mode, args.cache_part)
    if path.is_file() and not args.rerun_reason:
        # A and B use different splits. Never silently reuse a cache from a different task.
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (
            saved["paths"] != paths
            or saved["smoke"] != args.smoke
            or saved["weight_sha256"] != data.WEIGHT_SHA256
        ):
            raise ValueError(
                f"Different cache contents at {path}. Choose a fresh --output directory."
            )
        print(f"Reusing {path}", flush=True)
        return
    from torchvision.models import ResNet18_Weights, resnet18

    part = "B"
    with Run(
        args,
        f"resnet18-cache-{args.cache_mode}",
        part,
        "feature_extraction",
        None,
        architecture="resnet18",
        modality="image",
    ) as run:
        weights = torch.load(
            data.check_weights(args.dataset), map_location="cpu", weights_only=True
        )
        model = resnet18(weights=None)
        model.load_state_dict(weights)
        model.fc = torch.nn.Identity()
        model.requires_grad_(False).eval().to(args.device)
        transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
        run.begin_work()
        full_count = len(paths)
        if args.smoke:
            full_count = len(
                data.cache_paths(args.dataset, False, args.cache_mode, args.cache_part)
            )
        run.record.update(
            sample_count=len(paths),
            dataset_fraction=len(paths) / full_count,
            available_split_count=full_count,
            split=f"shared_images_{args.cache_mode}",
        )
        images = data.ImagePaths(args.dataset / "CrisisMMD_v2.0", paths, transform)
        batches = DataLoader(images, batch_size=args.batch_size)
        features = []
        with torch.inference_mode():
            for index, batch in enumerate(batches, 1):
                features.append(model(batch.to(args.device)).cpu())
                if index % 20 == 0 or index == len(batches):
                    print(
                        f"Cache: {min(index * args.batch_size, len(paths))}/{len(paths)}",
                        flush=True,
                    )
        with atomic_path(path) as temporary:
            torch.save(
                {
                    "paths": paths,
                    "features": torch.cat(features),
                    "weight_sha256": data.WEIGHT_SHA256,
                    "smoke": args.smoke,
                },
                temporary,
            )
        run.record["cache_path"] = str(path)
    print(f"Saved {path}", flush=True)


def export_logs(output):
    """Retain completed and failed activities in the same ledger."""
    write_csv(output / "experiment_log.csv", read_logs(output, include_smoke=True))


def main():
    args = arguments()
    if args.experiment == "list":
        for suite, names in SUITES.items():
            print(f"{suite}: {', '.join(names)}")
        return
    setup(args)
    cache = args.output / "resnet18_features.pt"
    test_cache = args.output / "resnet18_test_features.pt"
    if args.experiment == "impact-report":
        from impact_report import generate

        generate(args)
        return
    if args.experiment == "cache":
        try:
            build_cache(args, test_cache if args.cache_mode == "test" else cache)
        finally:
            export_logs(args.output)
        return

    features = data.Features(cache, args.smoke)
    names = SUITES.get(args.experiment, [args.experiment])
    try:
        if args.stage == "evaluate":
            evaluate(args, args.experiment, names, features, data.Features(test_cache, False))
        else:
            seeds = (0,) if args.smoke else (args.seed,) if args.seed is not None else SEEDS
            for name in names:
                for seed in seeds:
                    fit(args, name, EXPERIMENTS[name], seed, features)
    finally:
        export_logs(args.output)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
