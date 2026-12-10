# Deep Learning

CrisisMMD deep learning coursework workspace.

## Dataset layout

The `datasets/` folder contains the official CrisisMMD v2.0 task files, prepared coursework TSV splits, download and verification scripts, and a verification report. The local dataset includes 18,082 images under `datasets/CrisisMMD_v2.0/data_image/` and the frozen ResNet18 weights at `datasets/pretrained/resnet18-f37072fd.pth`. Git excludes both. When setting up another machine, transfer the local assets or run `python3 datasets/download_crisismmd.py` for the dataset and fetch the weights separately from [PyTorch](https://download.pytorch.org/models/resnet18-f37072fd.pth). Save the weights to the path above, then run `python3 datasets/prepare_and_verify.py` to verify the full dataset.

All four prepared split groups match the coursework brief's expected counts. The local verification report records no missing image references or invalid images. The image and weight files were also checked against `datasets/SHA256SUMS.txt` after moving them into this repository.

## Run Part A on a UCL GPU workstation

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
python3 -m venv .venv
site_dir=$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')
printf '%s\n' /cs/student/comp0220/software/ > "$site_dir/comp0220-shared.pth"
.venv/bin/python -m pip install 'matplotlib==3.9.4' 'scikit-learn==1.6.1'
.venv/bin/python -m ipykernel install --prefix "$PWD/.venv" --name comp0220-part-a --display-name 'COMP0220 Part A GPU'
PART_A_REQUIRE_CUDA=1 PART_A_CHECKPOINT_DIR=checkpoints/part_a_final_cuda \
  PART_A_RESULTS_DIR=results/part_a_cuda .venv/bin/python -m jupyterlab
```

Use the **COMP0220 Part A GPU** kernel for the notebook. If you stage data on the workstation's temporary scratch disk, save the executed notebook and checkpoints to department home or project storage before the reservation ends.

## Reproduce the final Part A comparison on CPU

Run these commands from the repository root with Python 3.11 or newer. The default feature-cache folder is `checkpoints/part_a_features/`. To reuse an existing cache, set `PART_A_FEATURE_CACHE` to the directory containing its train, dev and test feature files. The notebook checks their image IDs and dimensions. When the files are absent, it extracts features from the corresponding local images.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-part-a.txt
.venv/bin/python -m ipykernel install --prefix "$PWD/.venv" --name crisismmd-part-a --display-name 'CrisisMMD Part A'
mkdir -p checkpoints/part_a_final
PART_A_DEVICE=cpu PART_A_CPU_THREADS=4 .venv/bin/python -m nbconvert \
  --to notebook --execute --ExecutePreprocessor.kernel_name=crisismmd-part-a \
  --ExecutePreprocessor.timeout=-1 --output-dir checkpoints/part_a_final \
  --output partA.executed partA.ipynb
```

`partA.ipynb` runs the train-only majority rule and four learned models on the same official splits. The learned runs use seeds 0, 1 and 2, Adam at 0.001, unweighted cross-entropy, batches of 64 and at most 20 epochs. Early stopping uses validation macro-F1 with patience 3. Fusion changes only the text encoder. Both variants take the same frozen ResNet18 features and use the same 608 → 128 → 2 classifier.

Final metrics, predictions, learning curves, confusion matrices and six example records are in [`results/part_a/`](results/part_a/). The BiLSTM fusion model had the highest mean validation macro-F1. Its [median-validation checkpoint](results/part_a/fusion_bilstm_seed0_best.pt) is published with the results. [`validation_selection.json`](results/part_a/validation_selection.json) records the seed and original training checkpoint path for each reported confusion matrix. The delivered run used four CPU threads on an Apple M1 Pro with 16 GiB RAM.

Set `PART_A_CHECKPOINT_DIR` and `PART_A_RESULTS_DIR` to new directories for a fresh reproduction that preserves the saved run. Keep the [dataset license](datasets/CrisisMMD_v2.0/licenses_by-nc-sa_4.0_legalcode.txt) with any redistribution.

## Part A environmental impact

The environmental report is at the end of [Part A](partA.ipynb). The run ledger, numeric summary and Matplotlib figure are in [`results/part_a/environmental/`](results/part_a/environmental/). To refresh the reports for the notebooks present in the current checkout without retraining, run:

```bash
.venv/bin/python environmental_impact.py --update-notebooks
```

The calculator uses the power, utilisation, PUE and UK carbon factor in [`environmental/assumptions.json`](environmental/assumptions.json). Adjust these profiles for different hardware. [`environmental/part_a_history.json`](environmental/part_a_history.json) contains the earlier Part A runs and their evidence sources. Leave unrecorded durations blank and state why. The notebooks time training and plot production separately. Use fresh checkpoint and results directories for additional experiments so their logs can be retained.

## Earlier Part A GPU tuning

These means cover seeds 0, 1 and 2 on the official test split. The RTX 4090 runs used the full dataset. Tuning used the validation split for model selection before evaluating the selected settings on test.

| Model | Test accuracy | Test macro-F1 | Train–validation accuracy gap |
| --- | ---: | ---: | ---: |
| Majority baseline | 67.14% | 0.4017 | — |
| Original TextCNN | 82.16% | 0.7942 | 14.3 points |
| Tuned TextCNN | 82.79% | 0.8003 | 9.8 points |
| Original frozen ResNet18 + linear head | 82.20% | 0.7924 | 1.0 points |
| Tuned frozen ResNet18 + linear head | 81.64% | 0.7924 | 1.2 points |

The tuned TextCNN used 64 filters per kernel size, 0.20 embedding dropout, 0.60 classifier dropout, 0.08 label smoothing and AdamW with learning rate 0.0007 and weight decay 0.06. Training was capped at seven epochs. The tuned image head used feature standardization and class weights fitted on training data, 0.25 dropout and AdamW with learning rate 0.001 and weight decay 0.03. The original image head achieved the higher test accuracy.

## Part C2 generalisation to a new disaster

[`partC2.ipynb`](partC2.ipynb) uses the Part A pairs and architectures in a separate experiment. The `part-C` branch descends from the completed `part-A` branch. Train on Harvey, Irma, Maria, Iraq–Iran and Sri Lanka, select checkpoints and the fusion configuration on California, and score Mexico after selection. Compare the training majority, BiLSTM text-only and frozen ResNet18 image-only baselines with uniform fusion and event-balanced fusion. Both fusion configurations draw 10,399 training examples per epoch and share the same classifier, optimiser and stopping rules.

Use the Part A environment above and run the following from the repository root. The notebook uses `checkpoints/part_c2_features/` for features in C2 split order. To build that cache from an existing Part A run, set `PART_C2_PART_A_CACHE` to the directory containing its three `resnet18_feats_*.pt` files. Otherwise the notebook extracts features from the local images using frozen ImageNet ResNet18.

```bash
mkdir -p checkpoints/part_c2_final
PART_C2_DEVICE=cpu PART_C2_CPU_THREADS=4 .venv/bin/python -m nbconvert \
  --to notebook --execute --ExecutePreprocessor.kernel_name=crisismmd-part-a \
  --ExecutePreprocessor.timeout=-1 --output-dir checkpoints/part_c2_final \
  --output partC2.executed partC2.ipynb
```

[`results/part_c2/`](results/part_c2/) contains the overlap audit, California selection, Mexico metrics and predictions, confusion matrices, learning curves and actual source-event draws. California selected uniform fusion. Its mean Mexico macro-F1 was 0.7706, compared with 0.7677 for event-balanced fusion and 0.7713 for image only. The run used four threads on an Apple M1 Pro and the existing Part A feature cache. The [selected uniform-fusion checkpoint](results/part_c2/fusion_uniform_seed0_best.pt) is published with the results.

For a run with a different configuration, set `PART_C2_CHECKPOINT_DIR` and `PART_C2_RESULTS_DIR` to new directories.

## Part C2 environmental impact

The environmental report is at the end of [Part C2](partC2.ipynb). See the [run ledger, numeric summary and chart](results/part_c2/environmental/), [earlier C2 activity and its sources](environmental/part_c2_history.json), and [combined A and C2 subtotal](environmental/combined_totals.json). The same calculator refreshes both notebooks from the saved logs.
