import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from utils.runtime import configure_compute_device


class TestComputeDeviceConfiguration(unittest.TestCase):
    def test_cpu_uses_torch_backend_and_disables_cuda(self):
        with patch.dict(os.environ, {}, clear=True):
            configure_compute_device("cpu")

            self.assertEqual(os.environ["KERAS_BACKEND"], "torch")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "-1")

    def test_cuda_device_is_selected_before_backend_import(self):
        with patch.dict(os.environ, {}, clear=True):
            configure_compute_device("cuda2")

            self.assertEqual(os.environ["KERAS_BACKEND"], "torch")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2")

    def test_rejects_unknown_devices(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                configure_compute_device("gpu0")


if __name__ == "__main__":
    unittest.main()
