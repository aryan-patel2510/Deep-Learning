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
setenv PART_A_CHECKPOINT_DIR checkpoints/part_a_cuda
```

Launch Jupyter from that terminal and run `partA.ipynb` with the Python kernel that passed the check. The notebook should print `Using device: cuda`. The two Part A settings make CUDA mandatory for this run and give it a separate checkpoint directory for GPU timing and resume.

On Beachcomber, the shared environment supplied CUDA-enabled PyTorch and TorchVision. The run used a project virtual environment that reused those packages and added Matplotlib 3.9.4 and scikit-learn 1.6.1. If the imports above fail for those two packages, the following commands reproduce that setup from the repository root in Bash or Zsh.

```bash
unset PYTHONPATH
python3 -m venv .venv
site_dir=$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')
printf '%s\n' /cs/student/comp0220/software/ > "$site_dir/comp0220-shared.pth"
.venv/bin/python -m pip install 'matplotlib==3.9.4' 'scikit-learn==1.6.1'
.venv/bin/python -m ipykernel install --prefix "$PWD/.venv" --name comp0220-part-a --display-name 'COMP0220 Part A GPU'
PART_A_REQUIRE_CUDA=1 PART_A_CHECKPOINT_DIR=checkpoints/part_a_cuda .venv/bin/python -m jupyterlab
```

Use the **COMP0220 Part A GPU** kernel for the notebook. If you stage data on the workstation's temporary scratch disk, save the executed notebook and checkpoints to department home or project storage before the reservation ends.

## Part A GPU results

These means cover seeds 0, 1 and 2 on the official test split. The RTX 4090 runs used the full dataset. Tuning used the validation split for model selection before evaluating the selected settings on test.

| Model | Test accuracy | Test macro-F1 | Train–validation accuracy gap |
| --- | ---: | ---: | ---: |
| Majority baseline | 67.14% | 0.4017 | — |
| Original TextCNN | 82.16% | 0.7942 | 14.3 points |
| Tuned TextCNN | 82.79% | 0.8003 | 9.8 points |
| Original frozen ResNet18 + linear head | 82.20% | 0.7924 | 1.0 points |
| Tuned frozen ResNet18 + linear head | 81.64% | 0.7924 | 1.2 points |

The tuned TextCNN used 64 filters per kernel size, 0.20 embedding dropout, 0.60 classifier dropout, 0.08 label smoothing and AdamW with learning rate 0.0007 and weight decay 0.06. Training was capped at seven epochs. The tuned image head used feature standardization and class weights fitted on training data, 0.25 dropout and AdamW with learning rate 0.001 and weight decay 0.03. The original image head achieved the higher test accuracy.
