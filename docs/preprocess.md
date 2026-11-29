# Running preprocessing separately

Install the `preprocess` Conda environment as described in the
[README](../README.md). Place the input images in a directory named after the
subject, inside the chosen data directory. For example:

```text
data/sub-00005/
├── sub-00005_acq-iso08_T1w.nii.gz
└── sub-00005_acq-T2sel_FLAIR.nii.gz
```

From the project root, initialize Conda and run preprocessing:

```bash
conda-activate
conda activate preprocess

python app/preprocess.py \
  -i sub-00005 \
  -t1 sub-00005_acq-iso08_T1w.nii.gz \
  -t2 sub-00005_acq-T2sel_FLAIR.nii.gz \
  -d "$PWD/data" \
  --preprocess

echo "Exit status: $?"
```

The `--preprocess` option enables registration and bias correction before brain
masking. CPU is the default; no additional option is needed. The command may
overwrite existing intermediate and output files in the subject directory.

Check that the exit status is `0` and that both brain-masked images exist:

```bash
ls -lh data/sub-00005/sub-00005_{t1,t2}_brain_final.nii.gz
```

If the command fails, retain the complete terminal output, including any error
messages preceding the traceback. Existing files from an earlier run do not
prove that the current run succeeded.
