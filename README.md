# CrisisMMD — Multimodal disaster classification

Can a tweet and its photograph tell us whether a disaster report is useful, what kind of help it describes and how well a model will handle a new event? These three experiments use the agreed tweet–image labels in CrisisMMD v2.0.

[All notebooks on main](https://github.com/aryan-patel2510/Deep-Learning/tree/main) · [part-A](https://github.com/aryan-patel2510/Deep-Learning/tree/part-A) · [part-B](https://github.com/aryan-patel2510/Deep-Learning/tree/part-B) · [part-C](https://github.com/aryan-patel2510/Deep-Learning/tree/part-C)

| Notebook | Task | Training | Validation | Test | Results |
| --- | --- | ---: | ---: | ---: | --- |
| [Part A](partA.ipynb) | Binary informativeness | 9,601 | 1,573 | 1,534 | [Means](results/part_a/summary.csv) · [Seeds](results/part_a/runs.csv) |
| [Part B](partB.ipynb) | Five humanitarian categories | 6,126 | 998 | 955 | [Means](results/part_b/mean_std.csv) · [Seeds](results/part_b/results_by_seed.csv) |
| [Part C2](partC2.ipynb) | Generalisation to a new disaster | 10,399 | 1,195 | 1,114 | [Means](results/part_c2/summary.csv) · [Seeds](results/part_c2/runs.csv) |

**To review the work**, open a notebook above. GitHub displays its saved tables and plots without a Python installation or the original photographs. Counts refer to tweet–image pairs.

[Set-up](#set-up) · [Run A](#part-a) · [Run B](#part-b) · [Run C2](#part-c2) · [Checkpoints](#evidence-and-checkpoints) · [Environmental impact](#environmental-impact)

Parts A and B use their official splits. C2 regroups the 12,708 binary pairs by disaster. Harvey, Irma, Maria, Iraq–Iran and Sri Lanka provide the training data. California is reserved for validation and Mexico for testing.

## Main findings

We report mean test macro-F1 over seeds 0, 1 and 2. The ± values are sample standard deviations. Macro-F1 gives each class equal weight. Compare models within each task because the labels and test populations differ.

**Part A.** TextCNN scored 0.8080 and the frozen image baseline scored 0.7954. Combining them raised macro-F1 to 0.8634. BiLSTM fusion reached 0.8650 ± 0.0041 and 88.09% accuracy. The difference between the two fusion models was smaller than the variation across seeds. See the [six examples](results/part_a/fusion_examples.csv) and the [confusion matrices](results/part_a/confusion_matrices.png).

**Part B.** Ordinary fusion reached 0.6939 ± 0.0023 and weighted fusion reached 0.6944 ± 0.0123. Accuracy fell from 82.02% to 81.22% with weighting. Ordinary fusion identified 3 of the 9 affected individuals in each run. Weighted fusion identified 3, 5 and 2. The [paired comparison](results/part_b/model_comparison.png) shows why the small gain in the mean needs care.

**Part C2.** California validation favoured uniform fusion over event balancing. On the Mexico earthquake, image features alone scored 0.7713, uniform fusion 0.7706 ± 0.0065 and balanced fusion 0.7677 ± 0.0139. Balancing increased informative recall but reduced macro-F1 on average. See the [event exposure](results/part_c2/source_event_exposure.png) and [overlap checks](results/part_c2/overlap_audit.csv).

## Evidence and checkpoints

- **Part A** · [Evaluation report](reports/partA.docx) · [Predictions](results/part_a/predictions.csv) · [Learning curves](results/part_a/learning_curves.png) · [Selected BiLSTM fusion checkpoint, seed 0](results/part_a/fusion_bilstm_seed0_best.pt)

- **Part B** · [Training code](part-b/train.py) · [Evaluation code](part-b/evaluation.py) · [All 12 runs](results/part_b/results_by_seed.csv) · [Summary](results/part_b/mean_std.csv)

- **Part C2** · [Evaluation report](reports/partC2.docx) · [Predictions](results/part_c2/predictions.csv) · [Learning curves](results/part_c2/learning_curves.png) · [Confusion matrices](results/part_c2/confusion_matrices.png) · [Selected uniform fusion checkpoint, seed 0](results/part_c2/fusion_uniform_seed0_best.pt)

**Part B evidence still to add.** The validation scores identify weighted fusion as the preferred model. Its median run used seed 2 and selected epoch 6. The checkpoint itself, per-pair predictions, per-class scores, confusion matrices, curves and run logs have yet to be supplied. The notebook checks the published scores directly. Any fresh runs are kept separate.

### Check the binary results without training

With Python 3.11 or newer, the [evidence check](reports/analysis/check_evidence.py) matches predictions to the split files, verifies macro-F1 and recalculates class scores, repeated-image sensitivity, vocabulary coverage and event sampling. The second command prints nothing when the published diagnostics match.

```bash
python3 reports/analysis/check_evidence.py
git diff --exit-code -- reports/analysis/diagnostics.json
```

## Set-up

Run the commands in Bash or Zsh from the repository root. In VS Code, choose the corresponding environment as the notebook kernel. The CPU commands write to `checkpoints/reproduction/` so that the original results remain intact.

Use separate environments. Part B pins PyTorch 2.5.1 and TorchVision 0.20.1, while A and C2 require newer versions. Install only the environment for the experiment you intend to run.

### Binary experiments

Use Python 3.11 or newer. The recorded CPU fits used Python 3.13.5, PyTorch 2.14.1 and TorchVision 0.29.1 on an Apple M1 Pro with 16 GiB of memory and four CPU threads. The [requirements](requirements-part-a.txt) allow compatible versions. Hardware and library changes may affect timings and scores.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-part-a.txt
.venv/bin/python -m ipykernel install --prefix "$PWD/.venv" --name crisismmd-part-a --display-name "CrisisMMD binary models"
```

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

The final comparisons use Adam at 0.001, batches of 64, at most 20 epochs and early stopping after three epochs without a higher validation macro-F1. Each learned model runs with three seeds. Confusion matrices use the seed with the median validation score. Model selection uses validation scores only.

## Part A

[Part A](partA.ipynb) compares a majority rule, TextCNN, a linear classifier on frozen ResNet18 features and two fusion models. The fusion head stays fixed when the text encoder changes. The first run stores image features in `checkpoints/part_a_features/`. Set `PART_A_FEATURE_CACHE` to reuse a verified cache.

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

## Part C2

[Part C2](partC2.ipynb) builds a fresh source-only vocabulary. Both fusion samplers draw 10,399 training pairs per epoch. The command assumes Part A has already cached its image features. To extract the vectors directly from local images, omit the `PART_C2_PART_A_CACHE` line.

```bash
mkdir -p checkpoints/reproduction/part_c2
PART_C2_DEVICE=cpu PART_C2_CPU_THREADS=4 \
  PART_C2_CHECKPOINT_DIR=checkpoints/reproduction/part_c2 \
  PART_C2_RESULTS_DIR=checkpoints/reproduction/results/part_c2 \
  PART_C2_FEATURE_CACHE=checkpoints/reproduction/part_c2_features \
  PART_C2_PART_A_CACHE="${PART_A_FEATURE_CACHE:-checkpoints/part_a_features}" \
  .venv/bin/python -m nbconvert \
  --to notebook --execute --ExecutePreprocessor.kernel_name=crisismmd-part-a \
  --ExecutePreprocessor.timeout=-1 --output-dir checkpoints/reproduction/part_c2 \
  --output partC2.executed partC2.ipynb
```

See the [configuration](results/part_c2/run_config.json), [California selection](results/part_c2/validation_selection.json) and [observed training draws](results/part_c2/sampled_events.csv). Only the frozen image features carry over from Part A.

<details>
<summary>Optional GPU setup and earlier Part A trials</summary>

Book one [UCL CS GPU workstation](https://tsg.cs.ucl.ac.uk/remote-gpu-workstations/) and open a terminal on it during the reservation. From the repository root, try the preconfigured COMP0220 environment in the base shell first. These commands use `tcsh`. In Bash or Zsh, use `export NAME=value` for the same variables.

```tcsh
setenv PYTHONPATH /cs/student/comp0220/software/
nvidia-smi
python3 -c 'import matplotlib, pandas, sklearn, torch, torchvision; from PIL import Image; assert torch.cuda.is_available(), "CUDA unavailable"; x = torch.ones(4, device="cuda", requires_grad=True); x.square().sum().backward(); print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda, x.grad.cpu().tolist())'
setenv PART_A_REQUIRE_CUDA 1
setenv PART_A_CHECKPOINT_DIR checkpoints/part_a_final_cuda
setenv PART_A_RESULTS_DIR results/part_a_cuda
```

Launch Jupyter from that terminal and run `partA.ipynb` with the Python kernel that passed the check. The notebook should print `Using device: cuda`. The Part A settings make CUDA mandatory and put the GPU checkpoints and results in separate directories.

On Beachcomber, the shared environment supplied CUDA-enabled PyTorch and TorchVision. The run used a project virtual environment that reused those packages and added Matplotlib 3.9.4 and scikit-learn 1.6.1. If the imports above fail for those two packages, the following commands reproduce that setup from the repository root in Bash or Zsh.

```bash
unset PYTHONPATH
python3 -m venv .venv-gpu
site_dir=$(.venv-gpu/bin/python -c 'import site; print(site.getsitepackages()[0])')
printf '%s\n' /cs/student/comp0220/software/ > "$site_dir/comp0220-shared.pth"
.venv-gpu/bin/python -m pip install 'matplotlib==3.9.4' 'scikit-learn==1.6.1' jupyterlab
.venv-gpu/bin/python -m ipykernel install --prefix "$PWD/.venv-gpu" --name comp0220-part-a --display-name 'COMP0220 Part A GPU'
PART_A_REQUIRE_CUDA=1 PART_A_CHECKPOINT_DIR=checkpoints/part_a_final_cuda \
  PART_A_RESULTS_DIR=results/part_a_cuda .venv-gpu/bin/python -m jupyterlab
```

Use the **COMP0220 Part A GPU** kernel for the notebook. If you stage data on the workstation's temporary scratch disk, save the executed notebook and checkpoints to department home or project storage before the reservation ends.

### Earlier GPU trials

These means cover seeds 0, 1 and 2 on the official test split. The earlier NVIDIA RTX 4090 runs used the full dataset. Tuning used the validation split for model selection before evaluating the selected settings on test.

| Model | Test accuracy | Test macro-F1 | Train–validation accuracy gap |
| --- | ---: | ---: | ---: |
| Majority baseline | 67.14% | 0.4017 | — |
| Original TextCNN | 82.16% | 0.7942 | 14.3 points |
| Tuned TextCNN | 82.79% | 0.8003 | 9.8 points |
| Original frozen ResNet18 + linear head | 82.20% | 0.7924 | 1.0 points |
| Tuned frozen ResNet18 + linear head | 81.64% | 0.7924 | 1.2 points |

The tuned TextCNN used 64 filters per kernel size, 0.20 embedding dropout, 0.60 classifier dropout, 0.08 label smoothing and AdamW with learning rate 0.0007 and weight decay 0.06. Training was capped at seven epochs. The tuned image head used feature standardisation and class weights fitted on training data, 0.25 dropout and AdamW with learning rate 0.001 and weight decay 0.03. The original image head achieved the higher test accuracy.

</details>

## Environmental impact

The [combined estimate](environmental/combined_totals.json) covers **A and C2 only**. Recorded work used an estimated 0.0189 kWh, equivalent to 2.48 g CO₂e. Varying power assumptions gives 1.18–4.53 g CO₂e. Missing durations are excluded and shared feature extraction is counted once. The estimates use [power assumptions](environmental/assumptions.json) and recorded timings. See the [Part A ledger](results/part_a/environmental/run_log.csv) and [C2 ledger](results/part_c2/environmental/run_log.csv).

To regenerate the summaries and plots from the published records, run the following. It rewrites the derived environmental files without training. Separate reproduction directories are excluded.

```bash
.venv/bin/python environmental_impact.py
```

Part B records new activity through [impact.py](part-b/impact.py). Its [report generator](part-b/impact_report.py) reads that run directory. The original training durations alone cannot establish the energy used by the team’s machine.

## Sources and licence

The [CrisisMMD dataset](https://arxiv.org/abs/1805.00713) is distributed under [CC BY-NC-SA 4.0](datasets/CrisisMMD_v2.0/licenses_by-nc-sa_4.0_legalcode.txt). The [original data documentation](datasets/CrisisMMD_v2.0/README.md) and [source checksums](datasets/SHA256SUMS.txt) are retained. The [published multimodal comparison](https://arxiv.org/abs/2004.11838) used a different image backbone and text initialisation. Our implementation uses [TextCNN](https://aclanthology.org/D14-1181/) and [TorchVision’s ImageNet ResNet18 weights and transforms](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
