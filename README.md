# Deep Learning

The notebook contains the experiments and a short account of the findings. The editable Word report contains the methods, detailed evaluation, limitations and environmental impact estimates.

| Experiment | Notebook | Report | Results |
| --- | --- | --- | --- |
| Part A · Binary informativeness | [Run Part A](partA.ipynb) | [Part A report](reports/partA.docx) | [Scores and examples](results/part_a/) |

In VS Code, select a Python kernel with the dependencies below. Use the contents links at the top of the notebook to navigate. The default output summarises each model. Set `PART_A_VERBOSE=1` before launching Jupyter to see each epoch.

## Prepare the data and environment

Run the following commands in Bash or Zsh from the repository root using Python 3.11 or newer. For the recorded CPU runs we used Python 3.13.5, PyTorch 2.14.1 and TorchVision 0.29.1. The requirements allow compatible versions. They may produce slightly different scores, timings or feature hashes.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-part-a.txt
.venv/bin/python -m ipykernel install --prefix "$PWD/.venv" --name crisismmd-part-a --display-name 'CrisisMMD Part A'
.venv/bin/python datasets/download_crisismmd.py
mkdir -p datasets/pretrained
curl --fail --location https://download.pytorch.org/models/resnet18-f37072fd.pth --output datasets/pretrained/resnet18-f37072fd.pth
.venv/bin/python datasets/prepare_and_verify.py
```

The downloader uses the [pinned source manifest](datasets/download_manifest.json). If the 18,082 images and ResNet18 weights are already present, skip the downloads. Neither belongs in the submission. The [verification report](datasets/verification_report.json) records the counts, missing files and overlap checks. Retain the [CrisisMMD licence](datasets/CrisisMMD_v2.0/licenses_by-nc-sa_4.0_legalcode.txt) when redistributing the data.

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

The CPU commands below keep new logs and checkpoints separate from the submitted results. They use four threads and all three seeds. Running the same command again resumes compatible checkpoints. Change both directory variables for a new experiment.

Part A builds features in `checkpoints/part_a_features/` if no cache exists. On a machine with a verified cache, optionally set `PART_A_FEATURE_CACHE` to the folder containing all three `resnet18_feats_*.pt` files first. The [original cache log](results/part_a/feature_cache.json) lists the Beachcomber paths.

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

`partA.ipynb` runs the train-only majority rule and four learned models on the same official splits. The learned runs use seeds 0, 1 and 2, Adam at 0.001, unweighted cross-entropy, batches of 64 and at most 20 epochs. Early stopping uses validation macro-F1 with patience 3. Fusion changes only the text encoder. Both variants take the same frozen ResNet18 features and use the same 608 → 128 → 2 classifier.

Final metrics, predictions, learning curves, confusion matrices and six example records are in [`results/part_a/`](results/part_a/). The BiLSTM fusion model had the highest mean validation macro-F1. Its [median-validation checkpoint](results/part_a/fusion_bilstm_seed0_best.pt) is published with the results. [`validation_selection.json`](results/part_a/validation_selection.json) records the seed and original training checkpoint path for each reported confusion matrix. The delivered run used four CPU threads on an Apple M1 Pro with 16 GiB RAM.

## Environmental impact records

The [Part A report](reports/partA.docx) describes the estimates for the original run. The calculator reads the saved run data and cell timings to rebuild the [environmental records](results/part_a/environmental/).

```bash
.venv/bin/python environmental_impact.py
```

The command updates the logs, summaries and charts without retraining or editing the notebook or Word report. If the results change, update the relevant report tables, figures and interpretation as well. The optional `--part-a-notebook` switch selects a different source of cell timings. Use these only with matching results in the standard results folders. The separate reproduction folders above are deliberately excluded from the published estimates.

The [assumptions](environmental/assumptions.json) specify power, utilisation, facility overheads and the UK carbon factor. Adjust them for different hardware. The [Part A history](environmental/part_a_history.json) records earlier experiments and their evidence sources. Leave unknown times blank and explain why they are missing.

## Earlier Part A GPU tuning

These means cover seeds 0, 1 and 2 on the official test split. The RTX 4090 runs used the full dataset. Tuning used the validation split for model selection before evaluating the selected settings on test.

| Model | Test accuracy | Test macro-F1 | Train–validation accuracy gap |
| --- | ---: | ---: | ---: |
| Majority baseline | 67.14% | 0.4017 | — |
| Original TextCNN | 82.16% | 0.7942 | 14.3 points |
| Tuned TextCNN | 82.79% | 0.8003 | 9.8 points |
| Original frozen ResNet18 + linear head | 82.20% | 0.7924 | 1.0 points |
| Tuned frozen ResNet18 + linear head | 81.64% | 0.7924 | 1.2 points |

The tuned TextCNN used 64 filters per kernel size, 0.20 embedding dropout, 0.60 classifier dropout, 0.08 label smoothing and AdamW with learning rate 0.0007 and weight decay 0.06. Training was capped at seven epochs. The tuned image head used feature standardisation and class weights fitted on training data, 0.25 dropout and AdamW with learning rate 0.001 and weight decay 0.03. The original image head achieved the higher test accuracy.
