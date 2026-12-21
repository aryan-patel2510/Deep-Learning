# CrisisMMD — Multimodal disaster classification

We use CrisisMMD v2.0 to identify informative disaster posts, classify humanitarian information and test whether a model transfers to a new disaster. Each example pairs a tweet with one photograph. Open any notebook to see the saved analysis without downloading the images or running the code.

| Notebook | Task | Training | Validation | Test | Results |
| --- | --- | ---: | ---: | ---: | --- |
| [Part A](partA.ipynb) | Binary informativeness | 9,601 | 1,573 | 1,534 | [Means](results/part_a/summary.csv) · [Seeds](results/part_a/runs.csv) |
| [Part B](partB.ipynb) | Five humanitarian categories | 6,126 | 998 | 955 | [Means](results/part_b/mean_std.csv) · [Seeds](results/part_b/results_by_seed.csv) |
| [Part C2](partC2.ipynb) | Generalisation to a new disaster | 10,399 | 1,195 | 1,114 | [Means](results/part_c2/summary.csv) · [Seeds](results/part_c2/runs.csv) |

Parts A and B use their official splits. C2 regroups the 12,708 binary pairs by disaster. Harvey, Irma, Maria, Iraq–Iran and Sri Lanka provide the training data. California is reserved for validation and Mexico for testing.

## Main findings

We report mean test macro-F1 over seeds 0, 1 and 2. The ± values are sample standard deviations. Macro-F1 gives each class equal weight. Compare models within each task because the labels and test populations differ.

**Part A.** TextCNN scored 0.8080 and the frozen image baseline scored 0.7954. Combining them raised macro-F1 to 0.8634. BiLSTM fusion reached 0.8650 ± 0.0041 and 88.09% accuracy. The difference between the two fusion models was smaller than the variation across seeds. See the [six examples](results/part_a/fusion_examples.csv) and the [confusion matrices](results/part_a/confusion_matrices.png).

**Part B.** Weighted fusion reached 0.7231 ± 0.0170, compared with 0.6713 ± 0.0301 for ordinary fusion, 0.6140 for images and 0.5019 for text. Weighting improved every paired seed and raised accuracy from 81.82% to 82.09%. It found 5, 4 and 2 of the 9 affected individuals, against 3, 0 and 2. See the [paired comparison](results/part_b/model_comparison.png), [confusion matrices](results/part_b/confusion_matrices.png) and [per-class scores](results/part_b/per_class_mean_std.csv).

**Part C2.** California validation favoured uniform fusion over event balancing. On the Mexico earthquake, image features alone scored 0.7713, uniform fusion 0.7706 ± 0.0065 and balanced fusion 0.7677 ± 0.0139. Balancing increased informative recall but reduced macro-F1 on average. See the [event exposure](results/part_c2/source_event_exposure.png) and [overlap checks](results/part_c2/overlap_audit.csv).

## Evidence and checkpoints

Each results folder contains the configuration, individual predictions and class probabilities. The run tables above record the validation score, selected epoch, test metrics, trainable parameters and training time. We chose the representative seed for each model by median validation macro-F1.

| Part | Selected weights | Predictions | Figures |
| --- | --- | --- | --- |
| A | [BiLSTM fusion, seed 0](results/part_a/fusion_bilstm_seed0_best.pt) | [1,534 pairs per run](results/part_a/predictions.csv) | [Learning curves](results/part_a/learning_curves.png) · [Confusion matrices](results/part_a/confusion_matrices.png) |
| B | [Weighted fusion, seed 1](results/part_b/fusion_weighted_seed1_best.pt) | [955 pairs per run](results/part_b/predictions.csv) | [Learning curves](results/part_b/learning_curves.png) · [Confusion matrices](results/part_b/confusion_matrices.png) |
| C2 | [Uniform fusion, seed 0](results/part_c2/fusion_uniform_seed0_best.pt) | [1,114 pairs per run](results/part_c2/predictions.csv) | [Learning curves](results/part_c2/learning_curves.png) · [Confusion matrices](results/part_c2/confusion_matrices.png) |

The C2 checkpoint represents the sampling comparison. The image model achieved the highest California validation score overall.

### Check the results without training

From the repository root, use Python 3.11 or later. The [verification script](check_evidence.py) needs only the standard library. It matches the predictions against the official labels, recalculates macro-F1 for every run and checks for repeated images using the recorded checksums. It also checks the binary vocabularies, the event sampling frequencies and the five-class accuracy and weighted F1. Compare the regenerated [diagnostics](results/diagnostics.json) with the submitted copy. A clean comparison prints no differences.

```bash
python3 check_evidence.py
git diff --exit-code -- results/diagnostics.json
```

## Set-up

Run the commands in Bash or Zsh from the repository root. In VS Code, choose the corresponding environment as the notebook kernel. The CPU commands write to `checkpoints/reproduction/` so that the original results remain intact.

Use separate environments. Part B pins PyTorch 2.5.1 and TorchVision 0.20.1, while A and C2 require newer versions. Install only the environment for the experiment you intend to run.

### Binary experiments

Use Python 3.11 or newer. The recorded CPU fits used Python 3.13.5, PyTorch 2.14.1 and TorchVision 0.29.1 on an Apple M1 Pro with 16 GiB of memory and four CPU threads. The [requirements](requirements-part-a.txt) allow compatible versions. Hardware and library changes may affect timings and scores.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-part-a.txt
.venv/bin/python -m ipykernel install --prefix "$PWD/.venv" --name crisismmd-part-a --display-name "CrisisMMD binary models"
```

### Five-class experiment

The [Part B requirements](part-b/requirements.txt) were checked with Python 3.10. Python 3.11 or 3.12 can also be used with these pins. The published run used Python 3.10.12 with four CPU threads in a Linux virtual machine on an Apple M4 MacBook Air. Its [run configuration](results/part_b/run_config.json) records the hardware and commands.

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

The commands below use the binary environment. If you installed only Part B, set `PY=.venv-b/bin/python` instead on the first line.

```bash
PY=.venv/bin/python
"$PY" datasets/download_crisismmd.py
mkdir -p datasets/pretrained
curl --fail --location https://download.pytorch.org/models/resnet18-f37072fd.pth \
  --output datasets/pretrained/resnet18-f37072fd.pth
"$PY" datasets/prepare_and_verify.py
```

## Training and evaluation

The text models learn 128-dimensional embeddings from the training split and use up to 64 tokens per tweet. All image models use frozen ImageNet ResNet18 features with 512 components. The final comparisons use Adam at 0.001, batches of 64, at most 20 epochs and early stopping after three epochs without a higher validation macro-F1. Each learned model runs with three seeds. Confusion matrices use the seed with the median validation score. Model selection uses validation scores only.

### Part A

[Part A](partA.ipynb) compares a majority rule, TextCNN, a linear classifier on frozen ResNet18 features and two fusion models. The fusion head stays fixed when the text encoder changes. The first run stores image features in `checkpoints/reproduction/part_a_features/`. Set `PART_A_FEATURE_CACHE` to reuse a verified cache.

```bash
mkdir -p checkpoints/reproduction/part_a
PART_A_DEVICE=cpu PART_A_CPU_THREADS=4 \
  PART_A_CHECKPOINT_DIR=checkpoints/reproduction/part_a \
  PART_A_RESULTS_DIR=checkpoints/reproduction/results/part_a \
  .venv/bin/python -m nbconvert \
  --to notebook --execute --ExecutePreprocessor.kernel_name=crisismmd-part-a \
  --ExecutePreprocessor.timeout=-1 --output-dir checkpoints/reproduction/part_a \
  --output partA.executed partA.ipynb
```

The [run configuration](results/part_a/run_config.json) records the settings, device and split checksums. The [feature log](results/part_a/feature_cache.json) records the original extraction times. To start again with different settings, choose new checkpoint and results directories.

### Part B

[Part B](partB.ipynb) calls the [training scripts](part-b/train.py) in `part-b/`. Keep this folder alongside the notebook. It contains the [models](part-b/models.py), [training loop](part-b/engine.py), [evaluation](part-b/evaluation.py), dependencies and energy tracking. Ordinary and weighted fusion share a 640 → 128 → 5 classifier. Each class weight is the number of training pairs divided by five times the number of training pairs in that class.

Choose **one** mode. Set `PART_B_MODE=smoke` for one epoch on a small subset with validation only. Use `full` for the complete three-seed comparison below. The notebook extracts training and validation features first and builds a separate test cache after fitting.

```bash
mkdir -p checkpoints/reproduction/part_b
PART_B_MODE=full .venv-b/bin/python -m nbconvert \
  --to notebook --execute --ExecutePreprocessor.kernel_name=crisismmd-b \
  --ExecutePreprocessor.timeout=-1 --output-dir checkpoints/reproduction/part_b \
  --output partB.executed partB.ipynb
```

New results go to `checkpoints/reproduction/part_b/final/evaluation/part-b/`. Each model has a directory for each evaluation run. The selection file records the run and epoch. Look under `final/<experiment>/seed-<seed>/<run_id>/` for the corresponding weights and learning curve. Set `PART_B_OUTPUT_DIR` to start in another folder. [publish.py](part-b/publish.py) then collects the tables, predictions, figures, selected checkpoint and energy report in `published/` inside that folder. The full notebook run calls it automatically.

### Part C2

[Part C2](partC2.ipynb) builds a fresh source-only vocabulary. Both fusion samplers draw 10,399 training pairs per epoch. The command assumes Part A has already cached its image features. To extract the vectors directly from local images, omit the `PART_C2_PART_A_CACHE` line.

```bash
mkdir -p checkpoints/reproduction/part_c2
PART_C2_DEVICE=cpu PART_C2_CPU_THREADS=4 \
  PART_C2_CHECKPOINT_DIR=checkpoints/reproduction/part_c2 \
  PART_C2_RESULTS_DIR=checkpoints/reproduction/results/part_c2 \
  PART_C2_FEATURE_CACHE=checkpoints/reproduction/part_c2_features \
  PART_C2_PART_A_CACHE="${PART_A_FEATURE_CACHE:-checkpoints/reproduction/part_a_features}" \
  .venv/bin/python -m nbconvert \
  --to notebook --execute --ExecutePreprocessor.kernel_name=crisismmd-part-a \
  --ExecutePreprocessor.timeout=-1 --output-dir checkpoints/reproduction/part_c2 \
  --output partC2.executed partC2.ipynb
```

See the [configuration](results/part_c2/run_config.json), [California selection](results/part_c2/validation_selection.json) and [observed training draws](results/part_c2/sampled_events.csv). Only the frozen image features carry over from Part A.

## Environmental impact

The [combined estimate](environmental/combined_totals.json) covers **Parts A, B and C2**. Recorded work used an estimated 0.0223 kWh, equivalent to 2.92 g CO₂e. Varying power assumptions gives 1.39–5.27 g CO₂e. A and C2 account for 0.0189 kWh and Part B for 0.0034 kWh. Missing durations are excluded and shared feature extraction is counted once. The estimates use [power assumptions](environmental/assumptions.json) and recorded timings. See the [Part A ledger](results/part_a/environmental/run_log.csv), [Part B ledger](results/part_b/environmental/run_log.csv) and [C2 ledger](results/part_c2/environmental/run_log.csv).

To regenerate the summaries and plots from the published records, run the following. It rewrites the derived environmental files without training. Separate reproduction directories are excluded.

```bash
.venv/bin/python environmental_impact.py
```

Part B also provides a [separate estimate](results/part_b/environmental/impact_ledger.csv) based on measured CPU utilisation. The group calculation applies consistent power assumptions to recorded durations across all three parts. It includes [earlier Part B work](environmental/part_b_history.json). The report additionally accounts for 31 development activities reported by the group, including the unknown-word experiment. Their individual logs are unavailable here, so the broader report estimate of 0.0254 kWh cannot be rebuilt from this checkout alone.

## Sources and licence

The [CrisisMMD dataset](https://arxiv.org/abs/1805.00713) is distributed under [CC BY-NC-SA 4.0](datasets/CrisisMMD_v2.0/licenses_by-nc-sa_4.0_legalcode.txt). The [original data documentation](datasets/CrisisMMD_v2.0/README.md) and [source checksums](datasets/SHA256SUMS.txt) are retained. The [published multimodal comparison](https://arxiv.org/abs/2004.11838) used a different image backbone and text initialisation. Our implementation uses [TextCNN](https://aclanthology.org/D14-1181/) and [TorchVision’s ImageNet ResNet18 weights and transforms](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
