import torch


def main():
    print("PyTorch:", torch.__version__)
    print("XPU available:", torch.xpu.is_available())

    if not torch.xpu.is_available():
        raise SystemExit("Intel GPU is not available to PyTorch")

    print("Device:", torch.xpu.get_device_name(0))
    x = torch.rand((1024, 1024), device="xpu")
    result = x @ x
    torch.xpu.synchronize()
    print("XPU computation completed:", result.device)


if __name__ == "__main__":
    main()
