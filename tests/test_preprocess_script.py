import os
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "app" / "preprocess.sh"


class TestPreprocessScript(unittest.TestCase):
    def run_script(self, python_exit_code):
        with tempfile.TemporaryDirectory() as directory:
            bin_dir = Path(directory)
            conda = bin_dir / "conda"
            conda.write_text("#!/bin/sh\nprintf 'conda() { return 0; }\\n'\n")
            conda.chmod(0o755)
            python = bin_dir / "python3"
            python.write_text(f"#!/bin/sh\nexit {python_exit_code}\n")
            python.chmod(0o755)
            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
            env["CONDA_EXE"] = str(conda)
            return subprocess.run(
                ["bash", str(SCRIPT), "subject", "t1.nii.gz", "t2.nii.gz",
                 directory, "1", "0"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )

    def test_preprocessing_failure_propagates(self):
        result = self.run_script(37)
        self.assertEqual(result.returncode, 37, result.stderr)

    def test_successful_preprocessing_returns_success(self):
        result = self.run_script(0)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
