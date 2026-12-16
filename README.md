# CrisisMMD — Part B · Five humanitarian categories

Does weighting the loss help identify posts about affected people? We compare text, images and two versions of the same fusion model on the five humanitarian categories.

[All notebooks on main](https://github.com/aryan-patel2510/Deep-Learning/tree/main) · [part-A](https://github.com/aryan-patel2510/Deep-Learning/tree/part-A) · [part-B](https://github.com/aryan-patel2510/Deep-Learning/tree/part-B) · [part-C](https://github.com/aryan-patel2510/Deep-Learning/tree/part-C)

| Notebook | Task | Training | Validation | Test | Results |
| --- | --- | ---: | ---: | ---: | --- |
| [Part B](partB.ipynb) | Five humanitarian categories | 6,126 | 998 | 955 | [Means](results/part_b/mean_std.csv) · [Seeds](results/part_b/results_by_seed.csv) |

**To review the work**, open a notebook above. GitHub displays its saved tables and plots without a Python installation or the original photographs. Counts refer to tweet–image pairs.

[Set-up](#set-up) · [Run B](#part-b) · [Checkpoints](#evidence-and-checkpoints) · [Environmental impact](#environmental-impact)

## Main findings

We report mean test macro-F1 over seeds 0, 1 and 2. The ± values are sample standard deviations. Macro-F1 gives each class equal weight. Compare models within each task because the labels and test populations differ.

**Part B.** Ordinary fusion reached 0.6939 ± 0.0023 and weighted fusion reached 0.6944 ± 0.0123. Accuracy fell from 82.02% to 81.22% with weighting. Ordinary fusion identified 3 of the 9 affected individuals in each run. Weighted fusion identified 3, 5 and 2. The [paired comparison](results/part_b/model_comparison.png) shows why the small gain in the mean needs care.

## Evidence and checkpoints

- **Part B** · [Training code](part-b/train.py) · [Evaluation code](part-b/evaluation.py) · [All 12 runs](results/part_b/results_by_seed.csv) · [Summary](results/part_b/mean_std.csv)

**Part B evidence still to add.** The validation scores identify weighted fusion as the preferred model. Its median run used seed 2 and selected epoch 6. The checkpoint itself, per-pair predictions, per-class scores, confusion matrices, curves and run logs have yet to be supplied. The notebook checks the published scores directly. Any fresh runs are kept separate.

## Set-up

Run the commands in Bash or Zsh from the repository root. In VS Code, choose the corresponding environment as the notebook kernel. The CPU commands write to `checkpoints/reproduction/` so that the original results remain intact.

### Five-class experiment

The [Part B requirements](part-b/requirements.txt) were checked with Python 3.10. Python 3.11 or 3.12 can also be used with these pins. The original score tables record durations, but contain no hardware information.

```bash
python3.10 -m venv .venv-b
.venv-b/bin/python -m pip install -r part-b/requirements.txt
.venv-b/bin/python -m ipykernel install --prefix "$PWD/.venv-b" --name crisismmd-b --display-name "CrisisMMD Part B"
```

To verify all published Part B means and standard deviations without images, run the notebook in its default mode. A mismatch stops execution.

```bash
mkdir -p checkpoints/reproduction/part_b
PART_B_MODE=saved .venv-b/bin/python -m nbconvert \
  --to notebook --execute --ExecutePreprocessor.kernel_name=crisismmd-b \
  --ExecutePreprocessor.timeout=-1 --output-dir checkpoints/reproduction/part_b \
  --output partB.checked partB.ipynb
```

### Prepare local images for training

The repository includes the [prepared splits](datasets/coursework_splits/), [download manifest](datasets/download_manifest.json) and [verification report](datasets/verification_report.json). The 18,082 original photographs and pretrained weights stay on your machine. Skip the download commands if you already have these files.

```bash
PY=.venv-b/bin/python
"$PY" datasets/download_crisismmd.py
mkdir -p datasets/pretrained
curl --fail --location https://download.pytorch.org/models/resnet18-f37072fd.pth \
  --output datasets/pretrained/resnet18-f37072fd.pth
"$PY" datasets/prepare_and_verify.py
```

## Training and evaluation

The final comparisons use Adam at 0.001, batches of 64, at most 20 epochs and early stopping after three epochs without a higher validation macro-F1. Each learned model runs with three seeds. Confusion matrices use the seed with the median validation score. Model selection uses validation scores only.

## Part B

[Part B](partB.ipynb) uses the [existing model definitions](part-b/models.py) and [training loop](part-b/engine.py). Ordinary and weighted fusion share a 640 → 128 → 5 classifier. Each class weight is the number of training pairs divided by five times the number of training pairs in that class.

Choose **one** mode. Set `PART_B_MODE=smoke` for one epoch on a small subset with validation only. Use `full` for the complete three-seed comparison below. The notebook extracts training and validation features first and builds a separate test cache after fitting.

```bash
mkdir -p checkpoints/reproduction/part_b
PART_B_MODE=full .venv-b/bin/python -m nbconvert \
  --to notebook --execute --ExecutePreprocessor.kernel_name=crisismmd-b \
  --ExecutePreprocessor.timeout=-1 --output-dir checkpoints/reproduction/part_b \
  --output partB.executed partB.ipynb
```

New results go to `checkpoints/reproduction/part_b/final/evaluation/part-b/`. Each model has a directory for each evaluation run. The selection file records the run and epoch. Look under `final/<experiment>/seed-<seed>/<run_id>/` for the corresponding weights and learning curve. Set `PART_B_OUTPUT_DIR` to start in another folder.

<details>
<summary>Run Part B directly from the command line</summary>

These commands are equivalent to the full notebook run. Use either route once to avoid repeating the evaluation.

```bash
PY=.venv-b/bin/python
OUT=checkpoints/reproduction/part_b
"$PY" part-b/train.py cache --cache-part B --device cpu --output "$OUT"
"$PY" part-b/train.py part-b --device cpu --output "$OUT"
"$PY" part-b/train.py cache --cache-part B --cache-mode test --device cpu --output "$OUT"
"$PY" part-b/train.py part-b --stage evaluate --device cpu --output "$OUT"
"$PY" part-b/train.py impact-report --device cpu --output "$OUT"
```

</details>

## Environmental impact

Part B records new activity through [impact.py](part-b/impact.py). Its [report generator](part-b/impact_report.py) reads that run directory. The original training durations alone cannot establish the energy used by the team’s machine.

## Sources and licence

The [CrisisMMD dataset](https://arxiv.org/abs/1805.00713) is distributed under [CC BY-NC-SA 4.0](datasets/CrisisMMD_v2.0/licenses_by-nc-sa_4.0_legalcode.txt). The [original data documentation](datasets/CrisisMMD_v2.0/README.md) and [source checksums](datasets/SHA256SUMS.txt) are retained. The [published multimodal comparison](https://arxiv.org/abs/2004.11838) used a different image backbone and text initialisation. Our implementation uses [TextCNN](https://aclanthology.org/D14-1181/) and [TorchVision’s ImageNet ResNet18 weights and transforms](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
