# ZID-Net

ZID-Net is a PyTorch project for single image dehazing. This repository is prepared as a code-only GitHub release, with datasets, checkpoints, visual results, and paper materials excluded from version control.

## Overview

The current implementation centers on `ZID_Net` and includes:

- A backbone encoder-decoder dehazing network in `model_ZID.py`
- High-frequency feature extraction modules in `modules_ZID.py`
- A diffusion-style auxiliary branch for haze residual modeling
- Training and evaluation scripts for multiple benchmark datasets

## Main Files

- `train_ZID.py`: training entry
- `test_ZID.py`: evaluation / inference entry
- `model_ZID.py`: main ZID-Net model
- `modules_ZID.py`: model building blocks
- `dataset_ZID.py`: dataset loader
- `requirements.txt`: Python dependencies

## Environment

Recommended environment:

```bash
conda create -n zid-net python=3.8
conda activate zid-net
pip install -r requirements.txt
```

If you want to match the original PyTorch CUDA stack used in this project:

```bash
conda install pytorch==1.10.0 torchvision==0.11.0 torchaudio==0.10.0 cudatoolkit=11.3 -c pytorch -c conda-forge
pip install -r requirements.txt
```

## Dataset Layout

`train_ZID.py` and `test_ZID.py` expect datasets under the project root, for example:

```text
ZID-Net/
|-- datasets_train/
|   |-- Real-Thin/
|   |   |-- hazy/
|   |   `-- clean/
|   |-- Real-Dense/
|   |-- NYU/
|   |-- OTS/
|   `-- O-HAZY/
|-- datasets_test/
|   |-- Real-Thin/
|   |   |-- hazy/
|   |   `-- clean/
|   |-- Real-Dense/
|   |-- NYU/
|   |-- OTS/
|   `-- O-HAZY/
`-- ...
```

The scripts automatically generate `train.txt` and `test.txt` index files through `make.py`.

## Training

Example:

```bash
python train_ZID.py -learning_rate 1e-4 -train_batch_size 4 -train_epoch 60000 --type 5 --gpus 0
```

Current dataset type mappings:

- `0`: `Remote_Thin`
- `1`: `Remote_Moderate`
- `2`: `Remote_Thick`
- `3`: `Real-Thin`
- `4`: `Real-Dense`
- `5`: `NYU`
- `6`: `OTS`
- `7`: `O-HAZY`

## Testing

Example:

```bash
python test_ZID.py --type 5 --model_save_dir ./output_result_ZID/NYU/epoch_xxx_xx.xx_x.xxx.pkl --gpus 0
```

If `--model_save_dir` points to a folder, the script can load the best checkpoint with:

```bash
python test_ZID.py --type 5 --model_save_dir ./output_result_ZID/NYU --num best --gpus 0
```

## GitHub Scope

This public repository is intended to contain source code and lightweight metadata only:

- Keep: `*.py`, `requirements.txt`, `README.md`, `.gitignore`
- Exclude: datasets, checkpoints, output folders, TensorBoard logs, local figures, and office or paper files

If you later want to share pretrained weights, it is better to use GitHub Releases, Google Drive, or another artifact hosting service instead of committing them directly into the repository.
