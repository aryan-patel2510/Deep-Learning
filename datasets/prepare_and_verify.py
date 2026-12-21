"""Prepare coursework views without changing official samples or source files."""

from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv, hashlib, itertools, json, shutil
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "CrisisMMD_v2.0"
RAW = DATA / "task_data"
READY = ROOT / "coursework_splits"
SPLITS = ("train", "dev", "test")
MAP = {
    "injured_or_dead_people": "affected_individuals",
    "missing_or_found_people": "affected_individuals",
    "vehicle_damage": "infrastructure_and_utility_damage",
}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def inspect_image(path):
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.convert("RGB").load()
        return None
    except Exception as e:
        return {"path": str(path.relative_to(DATA)), "error": str(e)}


def main():
    report = {"split_counts": {}, "class_counts": {}, "missing_images": {}, "overlap": {}}
    # Only the two official agreed-label tasks supply the three submitted experiments.
    groups = {}
    for name, task, expected in [
        ("part_a", "informative", (9601, 1573, 1534)),
        ("part_b_5class", "humanitarian", (6126, 998, 955)),
    ]:
        groups[name] = {}
        for split, count in zip(SPLITS, expected):
            filename = f"task_{task}_text_img_agreed_lab_{split}.tsv"
            source = RAW / filename
            rows = read(source)
            assert len(rows) == count, (filename, len(rows), count)
            assert all(
                isinstance(r["tweet_id"], str) and isinstance(r["image_id"], str) for r in rows
            )
            target = READY / name / f"{split}.tsv"
            target.parent.mkdir(parents=True, exist_ok=True)
            if name == "part_b_5class":
                for r in rows:
                    for col in ("label", "label_text", "label_image"):
                        r[col] = MAP.get(r[col], r[col])
                write(target, rows)
                assert len({r["label"] for r in rows}) == 5
                if split == "test":
                    assert sum(r["label"] == "affected_individuals" for r in rows) == 9
            else:
                shutil.copyfile(source, target)
            groups[name][split] = rows
    combined = [r for split in SPLITS for r in groups["part_a"][split]]
    groups["part_c2_event_split"] = {s: [] for s in SPLITS}
    for row in combined:
        event = row["event_name"]
        split = (
            "dev"
            if event == "california_wildfires"
            else "test" if event == "mexico_earthquake" else "train"
        )
        groups["part_c2_event_split"][split].append(row)
    for split, count in zip(SPLITS, (10399, 1195, 1114)):
        rows = groups["part_c2_event_split"][split]
        assert len(rows) == count
        write(READY / "part_c2_event_split" / f"{split}.tsv", rows)
    for name, splits in groups.items():
        report["split_counts"][name] = {s: len(rows) for s, rows in splits.items()}
        report["class_counts"][name] = {
            s: dict(Counter(r["label"] for r in rows)) for s, rows in splits.items()
        }
        report["missing_images"][name] = {
            s: sorted({r["image"] for r in rows if not (DATA / r["image"]).is_file()})
            for s, rows in splits.items()
        }
        report["overlap"][name] = {}
        for a, b in itertools.combinations(SPLITS, 2):
            report["overlap"][name][a + "__" + b] = {
                col: len({r[col] for r in splits[a]} & {r[col] for r in splits[b]})
                for col in ("tweet_id", "image_id", "image")
            }
    images = sorted((DATA / "data_image").rglob("*"))
    images = [p for p in images if p.is_file()]
    print("Verifying image decodes:", len(images), flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        report["invalid_images"] = [r for r in pool.map(inspect_image, images) if r]
    report["image_files"] = len(images)
    # Check identical file bytes across the event-based C2 splits.
    c2 = groups["part_c2_event_split"]
    hashes = {}
    for split, rows in c2.items():
        hashes[split] = {
            hashlib.sha256((DATA / r["image"]).read_bytes()).hexdigest()
            for r in rows
            if (DATA / r["image"]).is_file()
        }
    report["c2_exact_image_content_overlap"] = {
        a + "__" + b: len(hashes[a] & hashes[b]) for a, b in itertools.combinations(SPLITS, 2)
    }
    weights = ROOT / "pretrained/resnet18-f37072fd.pth"
    weight_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    assert weight_hash == "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
    report["resnet18_sha256"] = weight_hash
    report["missing_image_references"] = sum(
        len(v) for task in report["missing_images"].values() for v in task.values()
    )
    report["status"] = (
        "PASS"
        if len(images) == 18082
        and not report["invalid_images"]
        and not report["missing_image_references"]
        else "CHECK_REQUIRED"
    )
    (ROOT / "verification_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest = json.loads((ROOT / "download_manifest.json").read_text(encoding="utf-8"))
    # SHA-256 manifest covers all downloaded source files, derived TSVs, and weights.
    paths = (
        [ROOT / i["local"] for i in manifest["files"]]
        + sorted(READY / group / f"{split}.tsv" for group in groups for split in SPLITS)
        + [weights]
    )
    with (ROOT / "SHA256SUMS.txt").open("w", encoding="utf-8") as f:
        for p in paths:
            f.write(
                hashlib.sha256(p.read_bytes()).hexdigest()
                + "  "
                + p.relative_to(ROOT).as_posix()
                + "\n"
            )
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "status",
                    "image_files",
                    "invalid_images",
                    "missing_image_references",
                    "split_counts",
                    "overlap",
                    "c2_exact_image_content_overlap",
                )
            },
            indent=2,
        ),
        flush=True,
    )
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
