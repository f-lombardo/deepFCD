# Intel GPU inference

Intel XPU support is experimental and applies to deepFCD inference, not
training. Preprocessing remains on CPU. A compatible Intel GPU, driver and
compute runtime are required; see the
[PyTorch Intel GPU guide](https://docs.pytorch.org/docs/2.15/notes/get_start_xpu.html).

## Set up the environment

From the project root, clone the existing `deepFCD` environment and install the
XPU build of PyTorch in the clone:

```bash
conda-activate
conda create -n deepFCD-xpu --clone deepFCD
conda activate deepFCD-xpu

python -m pip install "torch==2.15.0+xpu" \
  --index-url https://download.pytorch.org/whl/xpu
python -m pip check
python scripts/check_xpu.py
```

`pip check` should report no broken requirements. The GPU check should report
`XPU available: True` and `XPU computation completed: xpu:0`. If it does not,
check the driver, compute runtime and device permissions before proceeding.

## Run inference after separate preprocessing

First follow [preprocess.md](preprocess.md) to create the brain-masked images.
From the project root, use those images for inference:

```bash
conda activate deepFCD-xpu
unset CI_TESTING

python app/inference.py \
  sub-00005 \
  sub-00005_t1_brain_final.nii.gz \
  sub-00005_t2_brain_final.nii.gz \
  "$PWD/data" xpu 0 0
```

The two `0` arguments skip brain masking and preprocessing. Predictions are
written under `data/sub-00005/noel_deepFCD_dropoutMC/`. Use `xpu0`, `xpu1`, and
so on to select a specific Intel GPU; `xpu` selects the first.

**Limitation:** when preprocessed images are passed directly, the application
also uses them as references for inverse transformations. Outputs transformed
back to the original image space may therefore have incorrect geometry.

## Run preprocessing and inference together

To let the application run preprocessing on CPU before XPU inference, pass the
original image filenames and enable both options:

```bash
conda activate deepFCD-xpu
unset CI_TESTING

python app/inference.py \
  sub-00005 \
  sub-00005_acq-iso08_T1w.nii.gz \
  sub-00005_acq-T2sel_FLAIR.nii.gz \
  "$PWD/data" xpu 1 1
```

This may overwrite preprocessing outputs in the subject directory. The
`preprocess` Conda environment must also be installed; see the
[README](../README.md).

Both historical deepFCD checkpoints have been exercised on CPU and XPU with
synthetic patches, but end-to-end inference on reference MRI data has not yet
been validated. GPU memory requirements and performance depend on the hardware.
