"""Train each seed, select checkpoints on validation and score the saved models."""

import hashlib
import json
import random
import time


import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import DataLoader

import data
from impact import Run, atomic_path, write_csv, write_json
from models import CrisisModel

SEEDS = (0, 1, 2)


def dataset_identity(root, part):
    """Record the training and validation file hashes with each fit."""
    folder = root / "coursework_splits" / data.FOLDERS[part]
    return {
        split: hashlib.sha256((folder / f"{split}.tsv").read_bytes()).hexdigest()
        for split in ("train", "dev")
    }


def checkpoint_pointer(args, name, seed):
    base = args.output / args.run_type
    if args.trial:
        base /= args.trial
    return base / name / f"seed-{seed}" / "latest.json"


def loss_for(spec, targets, classes, device, class_weight_power):
    """Use training frequencies only. The unweighted baseline keeps the same model."""
    weights = None
    if spec.method == "class_weighted":
        counts = torch.bincount(targets, minlength=classes).float()
        if (counts == 0).any():
            raise ValueError("A class is missing from Part B training data.")
        weights = (targets.numel() / (classes * counts)).pow(class_weight_power)
    return nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None)


def macro(targets, predictions, classes):
    """Give each of the five class F1 scores equal weight."""
    return float(
        f1_score(
            targets, predictions, labels=list(range(classes)), average="macro", zero_division=0
        )
    )


def detailed_scores(targets, probabilities, spec):
    """Use all five classes even when a model never predicts one of them."""
    names = data.HUMANITARIAN
    predictions = probabilities.argmax(1)
    indices = list(range(len(names)))
    precision, recall, scores, support = precision_recall_fscore_support(
        targets, predictions, labels=indices, zero_division=0
    )
    matrix = confusion_matrix(targets, predictions, labels=indices)
    scores_by_class = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(scores[i]),
            "support": int(support[i]),
            "correct": int(matrix[i, i]),
        }
        for i, label in enumerate(names)
    }
    result = {
        "macro_f1": float(scores.mean()),
        "accuracy": float(accuracy_score(targets, predictions)),
        "weighted_f1": float(np.average(scores, weights=support)),
        "per_class": scores_by_class,
    }
    return result, matrix


@torch.inference_mode()
def predict(model, loader, device, criterion=None):
    """Collect class probabilities and optional loss without updating the model."""
    model.eval()
    observed, predicted = [], []
    total_loss = 0.0
    for tokens, image, targets in loader:
        logits = model(tokens.to(device), image.to(device))
        probabilities = logits.softmax(dim=1)
        if criterion is not None:
            total_loss += criterion(logits, targets.to(device)).item() * len(targets)
        observed.append(targets)
        predicted.append(probabilities.cpu())
    return (
        torch.cat(observed).numpy(),
        torch.cat(predicted).numpy(),
        total_loss / len(loader.dataset),
    )


def loader(collection, batch_size, seed=None):
    """Shuffle training batches reproducibly and keep evaluation data in file order."""
    return DataLoader(
        collection,
        batch_size=batch_size,
        shuffle=seed is not None,
        generator=torch.Generator().manual_seed(seed) if seed is not None else None,
    )


def options(args, spec, count, split):
    full = data.COUNTS[spec.part][data.SPLITS.index(split)]
    return {
        "split": split,
        "sample_count": count,
        "available_split_count": full,
        "dataset_fraction": count / full,
        "architecture": "cnn" if spec.use_text else None,
        "modality": spec.modality,
        "method": spec.method,
        "heads": "standard",
        "learning_rate": args.lr,
        "epoch_budget": args.epochs,
        "early_stopping_patience": args.patience,
        "tuning_trial": args.trial,
        "class_weight_power": (
            args.class_weight_power if spec.method == "class_weighted" else None
        ),
    }


def fit(args, name, spec, seed, features):
    """Train one seed and retain the first checkpoint with the best validation macro-F1."""
    pointer = checkpoint_pointer(args, name, seed)
    if pointer.is_file() and not args.rerun_reason:
        previous = json.loads(pointer.read_text(encoding="utf-8"))
        expected_alpha = args.class_weight_power if spec.method == "class_weighted" else None
        if (
            previous["dataset_sha256"] != dataset_identity(args.dataset, spec.part)
            or previous.get("class_weight_power") != expected_alpha
            or any(
                previous[key] != getattr(args, key)
                for key in ("lr", "batch_size", "epochs", "patience")
            )
        ):
            raise ValueError(
                f"{name}/{seed} has a different saved configuration. "
                "Use --rerun-reason or a different --output."
            )
        if not (pointer.parent / previous["run_id"] / "checkpoint.pt").is_file():
            raise FileNotFoundError(
                f"Checkpoint missing for {name}/{seed}. Use --rerun-reason to refit."
            )
        print(f"Reusing {name} seed={seed}: {previous['run_id']}", flush=True)
        return previous

    full_count = data.COUNTS[spec.part][0]
    with Run(
        args, name, spec.part, "training", seed, **options(args, spec, full_count, "train")
    ) as run:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        run.begin_work()
        rows = data.read_rows(args.dataset, spec.part, "train", args.smoke)
        run.record.update(options(args, spec, len(rows), "train"))
        run.record["cache_reused"] = spec.use_image
        training = data.dataset(args.dataset, spec, "train", args.smoke, features)
        train_loader = loader(training, args.batch_size, seed)
        validation = loader(
            data.dataset(args.dataset, spec, "dev", args.smoke, features), args.batch_size
        )
        vocab = data.vocabulary(args.dataset, spec.part, args.smoke) if spec.use_text else {}
        classes = len(data.HUMANITARIAN)
        model = CrisisModel(spec, len(vocab), classes).to(args.device)
        parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        criterion = loss_for(
            spec, training.tensors[-1], classes, args.device, args.class_weight_power
        )
        validation_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        directory = pointer.parent / run.id
        checkpoint = directory / "checkpoint.pt"
        history = []
        best_score, best_epoch = -1.0, 0
        fit_started = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_loss = 0.0
            for tokens, image, targets in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(tokens.to(args.device), image.to(args.device))
                loss = criterion(logits, targets.to(args.device))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(targets)
            values = {"epoch": epoch, "training_loss": train_loss / len(training)}
            # Use a common, unweighted validation loss for both fusion variants.
            targets, probabilities, validation_loss = predict(
                model, validation, args.device, validation_criterion
            )
            score = macro(targets, probabilities.argmax(1), classes)
            values.update(
                validation_macro_f1_complete=score,
                validation_macro_f1=score,
                validation_loss=validation_loss,
            )
            history.append(values)
            run.record.update(completed_epochs=epoch, stopped_epoch=epoch)
            if score > best_score:
                best_score, best_epoch = score, epoch
                run.record["validation_macro_f1"] = score
                with atomic_path(checkpoint) as temporary:
                    torch.save(
                        {
                            "state": model.state_dict(),
                            "vocabulary": vocab,
                            "experiment": name,
                            "seed": seed,
                            "epoch": epoch,
                            "labels": list(data.HUMANITARIAN),
                        },
                        temporary,
                    )
            print(f"{name} seed={seed} epoch={epoch} val_macro_f1={score:.4f}", flush=True)
            if epoch - best_epoch >= args.patience:
                run.record["status"] = "early_stopped"
                break
        summary = {
            "experiment": name,
            "seed": seed,
            "run_id": run.id,
            "selected_epoch": best_epoch,
            "completed_epochs": epoch,
            "validation_macro_f1": best_score,
            "trainable_parameters": parameter_count,
            "training_time_s": time.perf_counter() - fit_started,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "patience": args.patience,
            "class_weight_power": (
                args.class_weight_power if spec.method == "class_weighted" else None
            ),
            "dataset_sha256": dataset_identity(args.dataset, spec.part),
        }
        write_csv(directory / "learning_curve.csv", history)
        write_json(directory / "training.json", summary)
        run.record.update(
            selected_epoch=best_epoch,
            trainable_parameters=parameter_count,
            checkpoint=str(checkpoint),
            validation_sample_count=len(validation.dataset),
        )
    write_json(pointer, summary)
    return summary


def restore(args, name, spec, seed):
    """Check that the current splits match those used to select the checkpoint."""
    pointer = checkpoint_pointer(args, name, seed)
    if not pointer.is_file():
        raise FileNotFoundError(f"Train {name} seed={seed} before running evaluation.")
    result = json.loads(pointer.read_text(encoding="utf-8"))
    if result["dataset_sha256"] != dataset_identity(args.dataset, spec.part):
        raise ValueError(
            f"Training data or validation data changed since {name} seed={seed} was trained."
        )
    checkpoint = pointer.parent / result["run_id"] / "checkpoint.pt"
    return {**result, "checkpoint": str(checkpoint)}


def load_model(args, name, spec, metadata):
    """Restore the selected weights after checking the label order and seed."""
    saved = torch.load(metadata["checkpoint"], map_location="cpu", weights_only=True)
    vocab = data.vocabulary(args.dataset, spec.part, args.smoke) if spec.use_text else {}
    if (
        saved["experiment"] != name
        or saved["seed"] != metadata["seed"]
        or saved["epoch"] != metadata["selected_epoch"]
        or saved["vocabulary"] != vocab
        or saved["labels"] != list(data.HUMANITARIAN)
    ):
        raise ValueError(f"Checkpoint metadata does not match {name}: {metadata['checkpoint']}")
    model = CrisisModel(spec, len(vocab), len(data.HUMANITARIAN))
    model.load_state_dict(saved["state"])
    return model.to(args.device)


def predictions(args, name, spec, split, config, features):
    """Score the chosen checkpoint in split order for the per-pair export."""
    model = load_model(args, name, spec, config)
    batch = data.dataset(args.dataset, spec, split, args.smoke, features)
    targets, probabilities, _ = predict(model, loader(batch, args.batch_size), args.device)
    return targets, probabilities
