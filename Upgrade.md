# Python and library upgrade

## Objective and version selection

The migration moves the main `deepFCD` environment from Python 3.8 / Theano /
Keras 2 to Python 3.13, Keras 3 and the PyTorch backend. Python 3.15 is newer,
but ANTsPy 0.6.3 publishes Linux wheels only up to CPython 3.13; Python 3.13 is
therefore the newest target that can be installed without compiling ANTsPy
locally.

The dependencies in `app/requirements.txt` follow the current releases
compatible with this target. ANTsPy 0.6.3 requires `numpy <2.4` and
`scipy <1.16`, so NumPy 2.3.5 and SciPy 1.15.3 are the newest compatible
versions, not the newest releases overall.

## Changes made

- Replaced Theano 1.0.4, Keras 2.2.4 and PyGPU in the main runtime with
  Keras 3.15.1 and PyTorch 2.15.0; models retain `channels_first` inputs.
- Updated the Keras 3 layer construction APIs and explicitly set Adadelta's
  learning rate to 1.0, matching the previous version's default.
- Rewrote Monte Carlo dropout using `model(..., training=True)`.
- Replaced `HDF5Matrix`, which was removed from Keras, with a `PyDataset` that
  reads batches from the file without loading the entire dataset into memory.
- Updated ANTsPy, NumPy, SciPy, h5py, nibabel, pandas, scikit-image,
  scikit-learn and other Python packages; added `openpyxl` and `nvidia-ml-py`,
  which were already used by the code.
- Replaced the removed Nibabel `get_data()` access with `dataobj`, preserving
  the volume's dtype.
- Updated the main containers and CI to CUDA 13.2.1 and Miniforge 26.9.4-2;
  CUDA device selection now uses `CUDA_VISIBLE_DEVICES`.
- Also updated `deepMask` preprocessing to Python 3.13 with ANTsPy 0.6.3,
  ANTsPyNet 0.3.2, TensorFlow 2.21 and PyTorch 2.15; ANTsPy's constraints
  keep NumPy at 2.3.5 and SciPy at 1.15.3.
- Updated `deepMask` for recent PyTorch, NumPy and scikit-learn APIs, replaced
  implicit softmax with `dim=1`, and made the ANTsPyNet import conditional so
  it is not required in paths using the deepMask model.
- The Dockerfile now uses the submodule already present in the checkout
  instead of cloning upstream and creates both environments with Python 3.13.
- Local installation instructions use the host's `conda-activate` command,
  which initializes `$HOME/miniforge3`; containers remain self-contained and
  initialize their own Miniforge installation.
- Added focused tests for HDF5 loading and device selection.
- Made the preprocessing wrapper propagate failures instead of continuing
  inference after a failed preprocessing command.
- Added experimental Intel XPU device selection for deepFCD inference;
  preprocessing remains on CPU when XPU is selected.
- Updated the README, CI inference workflow and Docker runner.

## Remaining validation / risks

- The `preprocess` environment is separate from `deepFCD`; package installation
  in the intended host Conda environment and loading of the original `deepMask`
  checkpoint still need verification. The numerical behavior of masking has not
  been compared against reference MRI data.
- The standalone Dockerfiles in the submodule (`app/deepMask/Dockerfile` and
  `Dockerfile-gpu`) retain legacy base images; the main `deepFCD` Dockerfile
  does not use them and instead includes the updated submodule.
- `parallel_gpu` is disabled in the current flow and the old `multi_gpu_model`
  has been removed. If enabled, it now produces a clear error; a distributed
  Keras strategy requires separate work.
- `atlasreader` is still installed from the `master` branch of the
  `ravnoor/atlasreader` fork, because it has not been verified whether the PyPI
  release includes the fork's changes.
- Historical HDF5 models are loaded with `compile=False` to avoid deserializing
  the legacy optimizer. Both checkpoints have been exercised with synthetic
  inputs on CPU and Intel XPU, but predictions still need to be compared with
  historical results on reference MRI data.
- XPU inference has not been validated end-to-end on MRI volumes. Its memory
  requirements and performance on the target GPU remain to be established.
- Historical notebooks have not been converted and may still contain
  Theano/Keras 2 instructions.

## Verification

Completed:

- `python3 -m unittest tests/test_runtime.py`: 3 tests passed.
- In the `deepFCD-xpu` environment, runtime, preprocessing-wrapper and HDF5
  dataset tests passed. Both historical HDF5 checkpoints were also loaded and
  run on CPU and Intel XPU with synthetic patches; deterministic predictions
  matched within tolerance, and batched Monte Carlo inference ran on XPU.
- Syntax parsing of the 27 Python files in `app/` and `tests/`.
- Syntax compilation of the Python files in `app/` and `tests/` with
  `python3 -m compileall -q app tests` (local Python 3.12 interpreter).
- `git diff --check`.
- Docker Compose configuration validation; it only warns that the runtime
  variables `GH_TOKEN`, `GH_OWNER` and `GH_REPOSITORY` are not set here.

Not completed: image build, validation of the original deepMask checkpoint, and
end-to-end comparison of MRI predictions with historical reference results.
