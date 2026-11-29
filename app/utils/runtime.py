import os
import re


def configure_compute_device(device):
    os.environ["KERAS_BACKEND"] = "torch"

    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        return

    match = re.fullmatch(r"cuda([0-9]*)", device)
    if match is None:
        raise ValueError(
            "device must be 'cpu', 'cuda', or a CUDA device such as 'cuda0'"
        )

    os.environ["CUDA_VISIBLE_DEVICES"] = match.group(1) or "0"
