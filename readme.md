# SC-downtask

This repository contains the downstream Sentinel-2 classification experiment
for artifact evaluation. It trains the same multilabel ResNet-18 classifier
twice and compares:

1. original Sentinel-2 images; and
2. compressed/reconstructed Sentinel-2 images.

The reconstructed images are provided in the public demo dataset. No image
reconstruction model, reconstruction checkpoint, or companion inference
repository is needed.

## Requirements

- Linux x86-64;
- Conda or Miniconda;
- Internet access for Python packages, the ModelScope dataset, and the
  ResNet-18 ImageNet weights;
- approximately 8 GB of free disk space; and
- one CUDA-capable GPU is recommended. CPU execution is supported but slower.

The complete procedure below was verified on 2026-07-20 with Python 3.10.20,
PyTorch 2.4.0+cu121, TorchVision 0.19.0+cu121, and one NVIDIA A800 GPU.

## One-command reproduction (recommended for AE)

After cloning the repository, run the following command from its root:

```bash
bash run_ae.sh
```

The script performs the complete bare-machine workflow without Slurm:

1. creates (or reuses) the `sc-downtask` Conda environment;
2. installs all tested dependency versions;
3. verifies the Python environment;
4. downloads and checks the ModelScope demo dataset;
5. downloads the TorchVision ResNet-18 weights; and
6. runs both 20-epoch downstream experiments in the foreground.

Progress is printed to the terminal, and training output is also saved to
`downstream_training.log`. Conda/Miniconda and Internet access are the only
software prerequisites. The remaining sections document the same procedure
step by step and provide a Slurm alternative.

## Step 1: clone the repository

```bash
git clone https://github.com/wxyww2049/SC-downtask.git
cd SC-downtask
```

All commands below must be run from the repository root.

## Step 2: create the environment

```bash
conda create -n sc-downtask python=3.10 pip -y
conda activate sc-downtask

python -m pip install \
  torch==2.4.0 \
  torchvision==0.19.0 \
  numpy==1.26.4 \
  rasterio==1.4.4 \
  scikit-learn==1.7.2 \
  modelscope==1.38.1
```

This installs the CUDA 12.1 PyTorch wheel on Linux. The tested environment
occupies approximately 5.4 GB. Verify the installation with:

```bash
python - <<'PY'
import modelscope
import numpy
import rasterio
import sklearn
import torch
import torchvision

print('torch:', torch.__version__)
print('torchvision:', torchvision.__version__)
print('numpy:', numpy.__version__)
print('rasterio:', rasterio.__version__)
print('scikit-learn:', sklearn.__version__)
print('modelscope:', modelscope.__version__)
print('CUDA available:', torch.cuda.is_available())
PY
```

On a GPU machine, `CUDA available` should be `True`. The training script falls
back to CPU automatically if it is `False`.

## Step 3: download the demo dataset

Download only `SC_downtask_demo_data` from the public ModelScope repository:

```bash
modelscope download \
  --dataset wxyww2049/datasets \
  --include 'SC_downtask_demo_data/**' \
  --local_dir .
```

No ModelScope login or access token is required. The download is approximately
636 MB and creates the following layout:

```text
SC-downtask/
|-- readme.md
|-- run_ae.sh
|-- train_dyn.py
`-- SC_downtask_demo_data/
    |-- sentinel2/         # 48 original Sentinel-2 TIFFs
    |-- downstem_syn_s2/   # 20 reconstructed Sentinel-2 TIFFs
    `-- labels/            # 48 label TIFFs
```

The downstream experiment uses the 20 filenames present in all three
directories. Verify the download before training:

```bash
python - <<'PY'
from pathlib import Path

root = Path('SC_downtask_demo_data')
expected = {'sentinel2': 48, 'downstem_syn_s2': 20, 'labels': 48}
name_sets = []

for directory, expected_count in expected.items():
    names = {path.name for path in (root / directory).glob('*.tif')}
    assert len(names) == expected_count, (
        f'{directory}: expected {expected_count} TIFFs, found {len(names)}'
    )
    name_sets.append(names)

matching = set.intersection(*name_sets)
assert len(matching) == 20, f'Expected 20 matching samples, found {len(matching)}'
print('Dataset check passed: 20 matching samples.')
PY
```

Expected output:

```text
Dataset check passed: 20 matching samples.
```

## Step 4: run the complete downstream experiment

### Direct launch

On a workstation or an allocated GPU node, run:

```bash
conda activate sc-downtask
python -u train_dyn.py 2>&1 | tee downstream_training.log
```

The first launch automatically downloads the 44.7 MB TorchVision ResNet-18
weights to `~/.cache/torch/hub/checkpoints/`. If compute nodes cannot access
the Internet, cache the weights on a login node before submitting the job:

```bash
python - <<'PY'
from torchvision import models
models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
print('ResNet-18 weights are ready.')
PY
```

### Slurm launch

The following is the exact form used for the verified run. Change the
partition, memory, or time limit if required by the local cluster:

```bash
JOB_ID=$(sbatch --parsable \
  --job-name=sc-downstream-ae \
  --partition=compute \
  --gres=gpu:1 \
  --cpus-per-task=4 \
  --mem=32G \
  --time=02:00:00 \
  --output=downstream-%j.log \
  --wrap="conda run --no-capture-output -n sc-downtask python -u train_dyn.py")

echo "Submitted job: ${JOB_ID}"
squeue -j "${JOB_ID}"
tail -f "downstream-${JOB_ID}.log"
```

`tail -f` can be stopped with `Ctrl-C` without cancelling the training job.
Use `squeue -j "${JOB_ID}"` again to check its status.

## What the script runs

The 20 matching samples are split deterministically from their filenames:

- training: months 01-03, 12 images;
- validation: month 04, 4 images; and
- test: month 05, 4 images.

With random seed 42, the script then performs:

1. 20 epochs using the original Sentinel-2 images;
2. evaluation of the best original-image checkpoint on the test set;
3. 20 epochs using the reconstructed Sentinel-2 images; and
4. evaluation and an Original-versus-Compressed report.

Near the beginning, the log should report the following values:

```text
Device: cuda
Valid data pairs: 20

Final dataset split:
  - Train: 12 images
  - Val  : 4 images (region prefix: 4881_3344_13_2019_04)
  - Test : 4 images (region prefix: 4881_3344_13_2019_05)
```

The verified A800 run completed in approximately 2 minutes, excluding
environment installation and dataset download. Runtime depends on the GPU and
storage system.

## Outputs and reference sanity-check result

The run writes:

```text
best_model_ORIGINAL_S2.pth       # approximately 43 MB
best_model_COMPRESSED_S2.pth     # approximately 43 MB
downstream_training.log          # direct-launch log
```

A verified run on the provided demo data produced:

| Test metric | Original | Compressed | Difference |
|---|---:|---:|---:|
| Exact Accuracy | 0.2500 | 0.0000 | -0.2500 |
| Macro F1 | 0.6667 | 0.6667 | +0.0000 |
| mAP | 1.0000 | 1.0000 | +0.0000 |

This small public dataset is a pipeline sanity check, not the full benchmark.
The essential success criteria are that both 20-epoch runs finish, both
checkpoints are created, and the final comparison report is printed.

## Re-running and configuration

Running `train_dyn.py` again overwrites the two best-model checkpoints. The
main configuration is located at the top of `train_dyn.py`:

```python
BATCH_SIZE = 16
EPOCHS = 20
LR = 1e-4

VAL_REGION = "4881_3344_13_2019_04"
TEST_REGION = "4881_3344_13_2019_05"
```

No setting needs to be changed for the provided demo data.

## Troubleshooting

### `modelscope: command not found`

Activate the environment and confirm the package is installed:

```bash
conda activate sc-downtask
python -m pip show modelscope
```

### `CUDA available: False`

The program will use CPU, but training will be slower. For GPU execution,
confirm that the node has an NVIDIA driver compatible with the CUDA 12.1
PyTorch build and that a GPU was allocated by the scheduler.

### Zero valid data pairs

Run the dataset verification command in Step 3. The dataset directory must be
directly under the repository root, and corresponding files in all three
subdirectories must have identical names.

### ResNet-18 weight download fails on a compute node

Run the weight-caching command in Step 4 on an Internet-connected login node,
then resubmit the job. The default cache under the home directory must be
visible from the compute node.

### CUDA out of memory

Reduce `BATCH_SIZE` near the top of `train_dyn.py`. This changes throughput but
does not change the data split.
