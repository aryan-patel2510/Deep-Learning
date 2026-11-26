# Deep Learning

CrisisMMD deep learning coursework workspace.

## Dataset layout

The `datasets/` folder contains the official CrisisMMD v2.0 task files, prepared coursework TSV splits, download and verification scripts, and a verification report. Locally, it also contains 18,082 images under `datasets/CrisisMMD_v2.0/data_image/` and the frozen ResNet18 weights under `datasets/pretrained/`. Those large binary files are excluded from Git; download them with `datasets/download_crisismmd.py` when setting up another machine, then run `datasets/prepare_and_verify.py`.

All four prepared split groups match the coursework brief's expected counts. The local verification report records no missing image references or invalid images. The image and weight files were also checked against `datasets/SHA256SUMS.txt` after moving them into this repository.
