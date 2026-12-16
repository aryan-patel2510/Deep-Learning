# CrisisMMD — Part A · Binary informativeness

Does adding a photograph help distinguish informative disaster posts from irrelevant ones? We compare single modalities, then change the text encoder while keeping the fusion head fixed.

[All notebooks on main](https://github.com/aryan-patel2510/Deep-Learning/tree/main) · [part-A](https://github.com/aryan-patel2510/Deep-Learning/tree/part-A) · [part-B](https://github.com/aryan-patel2510/Deep-Learning/tree/part-B) · [part-C](https://github.com/aryan-patel2510/Deep-Learning/tree/part-C)

| Notebook | Task | Training | Validation | Test | Results |
| --- | --- | ---: | ---: | ---: | --- |
| [Part A](partA.ipynb) | Binary informativeness | 9,601 | 1,573 | 1,534 | [Means](results/part_a/summary.csv) · [Seeds](results/part_a/runs.csv) |

**To review the work**, open a notebook above. GitHub displays its saved tables and plots without a Python installation or the original photographs. Counts refer to tweet–image pairs.

[Set-up](#set-up) · [Run A](#part-a) · [Checkpoints](#evidence-and-checkpoints) · [Environmental impact](#environmental-impact)

## Main findings

We report mean test macro-F1 over seeds 0, 1 and 2. The ± values are sample standard deviations. Macro-F1 gives each class equal weight. Compare models within each task because the labels and test populations differ.

**Part A.** TextCNN scored 0.8080 and the frozen image baseline scored 0.7954. Combining them raised macro-F1 to 0.8634. BiLSTM fusion reached 0.8650 ± 0.0041 and 88.09% accuracy. The difference between the two fusion models was smaller than the variation across seeds. See the [six examples](results/part_a/fusion_examples.csv) and the [confusion matrices](results/part_a/confusion_matrices.png).

## Evidence and checkpoints

- **Part A** · [Evaluation report](reports/partA.docx) · [Predictions](results/part_a/predictions.csv) · [Learning curves](results/part_a/learning_curves.png) · [Selected BiLSTM fusion checkpoint, seed 0](results/part_a/fusion_bilstm_seed0_best.pt)

## Set-up

Run the commands in Bash or Zsh from the repository root. In VS Code, choose the corresponding environment as the notebook kernel. The CPU commands write to `checkpoints/reproduction/` so that the original results remain intact.

### Binary experiments

Use Python 3.11 or newer. The recorded CPU fits used Python 3.13.5, PyTorch 2.14.1 and TorchVision 0.29.1 on an Apple M1 Pro with 16 GiB of memory and four CPU threads. The [requirements](requirements-part-a.txt) allow compatible versions. Hardware and library changes may affect timings and scores.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-part-a.txt
.venv/bin/python -m ipykernel install --prefix "$PWD/.venv" --name crisismmd-part-a --display-name "CrisisMMD binary models"
```

### Prepare local images for training

The repository includes the [prepared splits](datasets/coursework_splits/), [download manifest](datasets/download_manifest.json) and [verification report](datasets/verification_report.json). The 18,082 original photographs and pretrained weights stay on your machine. Skip the download commands if you already have these files.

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

The [Part A summary](results/part_a/environmental/summary.json) covers recorded development, training, evaluation and artefact production. The estimates use [power assumptions](environmental/assumptions.json) and recorded timings. See the [Part A ledger](results/part_a/environmental/run_log.csv).

To regenerate the summaries and plots from the published records, run the following. It rewrites the derived environmental files without training. Separate reproduction directories are excluded.

```bash
.venv/bin/python environmental_impact.py
```

## Sources and licence

The [CrisisMMD dataset](https://arxiv.org/abs/1805.00713) is distributed under [CC BY-NC-SA 4.0](datasets/CrisisMMD_v2.0/licenses_by-nc-sa_4.0_legalcode.txt). The [original data documentation](datasets/CrisisMMD_v2.0/README.md) and [source checksums](datasets/SHA256SUMS.txt) are retained. The [published multimodal comparison](https://arxiv.org/abs/2004.11838) used a different image backbone and text initialisation. Our implementation uses [TextCNN](https://aclanthology.org/D14-1181/) and [TorchVision’s ImageNet ResNet18 weights and transforms](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
