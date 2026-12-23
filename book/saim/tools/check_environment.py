"""Check the reader environment without downloading data or models."""
import json
import platform
import sys


def main():
    try:
        import torch
        import pytest
    except ImportError as exc:
        print(f"Missing dependency: {exc}. Run bash setup_env.sh and conda activate moefs.",
              file=sys.stderr)
        return 1

    # Small CPU-only forward/backward check, independent of accelerators.
    x = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float64,
                     device="cpu", requires_grad=True)
    w = torch.tensor([[2., 0.], [0., 3.]], dtype=x.dtype, device="cpu")
    y = x @ w
    torch.testing.assert_close(y, x.new_tensor([[2., 6.], [6., 12.]]))
    y.sum().backward()
    torch.testing.assert_close(x.grad, x.new_tensor([[2., 3.], [2., 3.]]))
    versions = (platform.python_version(), torch.__version__.split("+")[0],
                pytest.__version__)
    reference = ("3.13.5", "2.10.0", "9.0.2")
    record = {
        "python": versions[0], "pytorch": str(torch.__version__),
        "pytest": versions[2], "platform": platform.platform(),
        "machine": platform.machine(), "executable": sys.executable,
        "reference_versions_match": versions == reference,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "cpu_forward_backward": "PASS",
    }
    print(json.dumps(record, indent=2))
    if versions != reference:
        print("Versions differ from the tested reference. Run the chapter tests; "
              "this environment is not the reference configuration.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
