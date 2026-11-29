import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

PREDICT = """
import json
import sys
import numpy as np
from utils.runtime import configure_compute_device

configure_compute_device(sys.argv[1], allow_xpu=True)
import keras
from utils.bayes_uncertainty_utils import predict_stochastic

model = keras.models.load_model(sys.argv[2], compile=False)
inputs = np.random.default_rng(42).random((2, 2, 16, 16, 16), dtype=np.float32)
prediction = model(inputs, training=False)
stochastic = model(inputs, training=True)
batched = predict_stochastic(model, inputs, batch_size=1)
print(json.dumps({
    "weights_device": str(model.weights[0].value.device),
    "prediction_device": str(prediction.device),
    "prediction": keras.ops.convert_to_numpy(prediction).tolist(),
    "stochastic_device": str(stochastic.device),
    "stochastic": keras.ops.convert_to_numpy(stochastic).tolist(),
    "batched": batched.tolist(),
}))
"""


@unittest.skipUnless(torch.xpu.is_available(), "Intel XPU is not available")
class TestXpuInference(unittest.TestCase):
    def run_prediction(self, device, checkpoint):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "app")
        result = subprocess.run(
            [sys.executable, "-c", PREDICT, device, str(checkpoint)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(result.stdout.strip().splitlines()[-1])

    def test_checkpoints_run_on_xpu_and_match_cpu(self):
        for index in (1, 2):
            with self.subTest(checkpoint=index):
                checkpoint = ROOT / "app" / "weights" / (
                    f"noel_deepFCD_dropoutMC_model_{index}.h5"
                )
                cpu = self.run_prediction("cpu", checkpoint)
                xpu = self.run_prediction("xpu", checkpoint)

                self.assertEqual(cpu["weights_device"], "cpu")
                self.assertEqual(cpu["prediction_device"], "cpu")
                self.assertEqual(xpu["weights_device"], "xpu:0")
                self.assertEqual(xpu["prediction_device"], "xpu:0")
                self.assertEqual(xpu["stochastic_device"], "xpu:0")
                self.assertTrue(np.isfinite(xpu["stochastic"]).all())
                self.assertEqual(np.shape(xpu["batched"]), (2, 2))
                self.assertTrue(np.isfinite(xpu["batched"]).all())
                np.testing.assert_allclose(
                    xpu["prediction"], cpu["prediction"], rtol=1e-4, atol=1e-5
                )


if __name__ == "__main__":
    unittest.main()
