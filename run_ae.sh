#!/usr/bin/env bash

set -Eeuo pipefail

ENV_NAME="sc-downtask"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

cd "${SCRIPT_DIR}"

log() {
    printf '\n[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

if ! command -v conda >/dev/null 2>&1; then
    printf '%s\n' \
        'ERROR: Conda was not found.' \
        'Install Miniconda or Anaconda, reopen the shell, and run this script again.' >&2
    exit 1
fi

if [[ ! -f train_dyn.py ]]; then
    printf '%s\n' 'ERROR: train_dyn.py is missing from the repository root.' >&2
    exit 1
fi

log "Preparing Conda environment: ${ENV_NAME}"
if conda run -n "${ENV_NAME}" python --version >/dev/null 2>&1; then
    log "Conda environment ${ENV_NAME} already exists; reusing it."
else
    conda create -n "${ENV_NAME}" python=3.10 pip -y
fi

log 'Installing the tested Python dependencies.'
conda run -n "${ENV_NAME}" python -m pip install \
    torch==2.4.0 \
    torchvision==0.19.0 \
    numpy==1.26.4 \
    rasterio==1.4.4 \
    scikit-learn==1.7.2 \
    modelscope==1.38.1

log 'Verifying the Python environment.'
conda run --no-capture-output -n "${ENV_NAME}" python - <<'PY'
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

log 'Downloading SC_downtask_demo_data from ModelScope.'
conda run --no-capture-output -n "${ENV_NAME}" modelscope download \
    --dataset wxyww2049/datasets \
    --include 'SC_downtask_demo_data/**' \
    --local_dir .

log 'Checking the downloaded dataset.'
conda run --no-capture-output -n "${ENV_NAME}" python - <<'PY'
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

log 'Preparing the TorchVision ResNet-18 weights.'
conda run --no-capture-output -n "${ENV_NAME}" python - <<'PY'
from torchvision import models

models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
print('ResNet-18 weights are ready.')
PY

log 'Starting the complete downstream experiment.'
log 'Training output is also being saved to downstream_training.log.'
conda run --no-capture-output -n "${ENV_NAME}" \
    python -u train_dyn.py 2>&1 | tee downstream_training.log

log 'Artifact-evaluation run completed successfully.'
printf '%s\n' \
    'Generated files:' \
    '  best_model_ORIGINAL_S2.pth' \
    '  best_model_COMPRESSED_S2.pth' \
    '  downstream_training.log'
