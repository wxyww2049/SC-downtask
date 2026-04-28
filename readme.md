# SC-downtask

This folder is used for downstream evaluation on Sentinel-2 data.  
It mainly compares downstream classification performance between:

- original Sentinel-2 images
- compressed / reconstructed Sentinel-2 images

## Download Models

```bash
    hf download Tongyi-MAI/Z-Image --local-dir ./z_image
```

## Files

### `train_dyn.py`

Main downstream training and evaluation script.

### `generate_compressed_S2_v2.py`

Data generation / reconstruction script.

### `readme.md`

This document.

## How To Run

### Step 1: Generate reconstructed Sentinel-2 images

Edit the paths inside `generate_compressed_S2_v2.py` first:

- `input_dir`
- `output_dir`
- `comp_ckpt`
- `vae_ckpt`
- `pretrained_model_name_or_path`
- `model_ckpt`

Then run:

```bash
python generate_compressed_S2_v2.py
```

This will generate reconstructed TIFF files in `output_dir`.

### Step 2: Run downstream classification comparison

Edit the paths inside `train_dyn.py` first:

- `S2_DIR_ORIG`
- `S2_DIR_COMP`
- `LABEL_DIR`

If needed, also adjust:

- `VAL_REGION`
- `TEST_REGION`
- `BATCH_SIZE`
- `EPOCHS`

Then run:

```bash
python train_dyn.py
```

This will:

- train on original images
- train on compressed images
- print the final comparison results on the test set

## Typical Order

```bash
python generate_compressed_S2_v2.py
python train_dyn.py
```
