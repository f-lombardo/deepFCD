import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import h5py
import numpy as np

from utils.hdf5_dataset import HDF5PatchDataset


class TestHDF5PatchDataset(unittest.TestCase):
    def setUp(self):
        temporary_file = tempfile.NamedTemporaryFile(delete=False)
        temporary_file.close()
        self.path = temporary_file.name
        self.data = np.arange(20, dtype=np.float32).reshape(5, 1, 2, 2, 1)
        self.labels = np.arange(10, dtype=np.int32).reshape(5, 2)

        with h5py.File(self.path, "w") as dataset:
            dataset.create_dataset("data", data=self.data)
            dataset.create_dataset("labels", data=self.labels)

    def tearDown(self):
        os.unlink(self.path)

    def test_reads_slices_and_final_partial_batch(self):
        batches = HDF5PatchDataset(self.path, start=1, end=5, batch_size=3)

        np.testing.assert_array_equal(batches[0][0], self.data[1:4])
        np.testing.assert_array_equal(batches[0][1], self.labels[1:4])
        np.testing.assert_array_equal(batches[1][0], self.data[4:5])
        np.testing.assert_array_equal(batches[1][1], self.labels[4:5])
        self.assertEqual(batches.shape, (4, 1, 2, 2, 1))

    def test_shuffled_batches_preserve_all_rows(self):
        batches = HDF5PatchDataset(
            self.path, start=0, end=5, batch_size=2, shuffle=True
        )

        rows = np.concatenate([batches[index][0] for index in range(len(batches))])

        np.testing.assert_array_equal(np.sort(rows[:, 0, 0, 0, 0]), [0, 4, 8, 12, 16])


if __name__ == "__main__":
    unittest.main()
