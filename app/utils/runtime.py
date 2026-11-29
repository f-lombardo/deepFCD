import os
import re


def preprocessing_environment():
    environment = os.environ.copy()
    environment.pop("KERAS_BACKEND", None)
    environment.pop("KERAS_TORCH_DEVICE", None)
    return environment


def configure_compute_device(device, *, allow_xpu=False):
    os.environ["KERAS_BACKEND"] = "torch"

    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        os.environ["KERAS_TORCH_DEVICE"] = "cpu"
        return

    match = re.fullmatch(r"cuda([0-9]*)", device)
    if match:
        os.environ["CUDA_VISIBLE_DEVICES"] = match.group(1) or "0"
        os.environ.pop("KERAS_TORCH_DEVICE", None)
        return

    match = re.fullmatch(r"xpu([0-9]*)", device)
    if match and allow_xpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        import torch

        index = int(match.group(1) or "0")
        if not hasattr(torch, "xpu") or not torch.xpu.is_available():
            raise RuntimeError("Intel XPU is not available in this PyTorch environment")
        if index >= torch.xpu.device_count():
            raise ValueError(f"Intel XPU device {index} is not available")
        os.environ["KERAS_TORCH_DEVICE"] = f"xpu:{index}"
        return

    choices = "'cpu', 'cuda', or a CUDA device such as 'cuda0'"
    if allow_xpu:
        choices += ", 'xpu', or an XPU device such as 'xpu0'"
    raise ValueError(f"device must be {choices}")
