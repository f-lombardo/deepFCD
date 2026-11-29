import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from utils.runtime import configure_compute_device, preprocessing_environment


class TestComputeDeviceConfiguration(unittest.TestCase):
    def test_preprocessing_does_not_inherit_keras_configuration(self):
        variables = {
            "KERAS_BACKEND": "torch",
            "KERAS_TORCH_DEVICE": "xpu:0",
            "CUDA_VISIBLE_DEVICES": "-1",
        }
        with patch.dict(os.environ, variables, clear=True):
            environment = preprocessing_environment()

            self.assertNotIn("KERAS_BACKEND", environment)
            self.assertNotIn("KERAS_TORCH_DEVICE", environment)
            self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "-1")

    def test_cpu_uses_torch_backend_and_disables_cuda(self):
        with patch.dict(os.environ, {}, clear=True):
            configure_compute_device("cpu")

            self.assertEqual(os.environ["KERAS_BACKEND"], "torch")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "-1")
            self.assertEqual(os.environ["KERAS_TORCH_DEVICE"], "cpu")

    def test_cuda_device_is_selected_before_backend_import(self):
        with patch.dict(os.environ, {}, clear=True):
            configure_compute_device("cuda2")

            self.assertEqual(os.environ["KERAS_BACKEND"], "torch")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2")

    def test_xpu_uses_requested_device_and_disables_cuda(self):
        xpu = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2)
        with patch.dict(os.environ, {}, clear=True), patch.dict(
            sys.modules, {"torch": SimpleNamespace(xpu=xpu)}
        ):
            configure_compute_device("xpu1", allow_xpu=True)

            self.assertEqual(os.environ["KERAS_TORCH_DEVICE"], "xpu:1")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "-1")

    def test_unavailable_xpu_fails_instead_of_falling_back(self):
        xpu = SimpleNamespace(is_available=lambda: False)
        with patch.dict(os.environ, {}, clear=True), patch.dict(
            sys.modules, {"torch": SimpleNamespace(xpu=xpu)}
        ):
            with self.assertRaisesRegex(RuntimeError, "XPU is not available"):
                configure_compute_device("xpu", allow_xpu=True)

    def test_rejects_out_of_range_xpu(self):
        xpu = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
        with patch.dict(os.environ, {}, clear=True), patch.dict(
            sys.modules, {"torch": SimpleNamespace(xpu=xpu)}
        ):
            with self.assertRaisesRegex(ValueError, "device 1 is not available"):
                configure_compute_device("xpu1", allow_xpu=True)

    def test_xpu_is_not_enabled_for_other_entry_points(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                configure_compute_device("xpu")

    def test_rejects_unknown_devices(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                configure_compute_device("gpu0")


if __name__ == "__main__":
    unittest.main()
