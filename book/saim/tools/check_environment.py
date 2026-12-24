"""Check the reader environment without downloading data or models."""
from importlib.metadata import version
import json
import platform
import sys


def version_context(versions):
    historical = ("3.13.5", "2.10.0", "9.0.2")
    return {
        "reader_runtime": "Python 3.12 with the companion requirements",
        "historical_python_torch_pytest": historical,
        "reference_versions_match": versions == historical,
        "version_note": "Historical version comparison only. See cpu_forward_backward for the smoke test.",
    }


def main():
    try:
        import numpy as np
        import torch
        import pytest
    except ImportError as exc:
        print(f"Missing dependency: {exc}. Run bash setup_env.sh and conda activate moefs.",
              file=sys.stderr)
        return 1

    # Exercise NumPy interop in both directions. Check the forward values and
    # d[mean((Xw)^2)]/dw = 2 X^T Xw / n, independent of any accelerators.
    x = np.array([[1., 2.], [-1., 0.], [2., 1.]])
    w = torch.tensor([0.5, -0.25], device="cpu", dtype=torch.float64, requires_grad=True)
    y = torch.from_numpy(x) @ w
    loss = y.square().mean()
    loss.backward()
    expected = x @ w.detach().numpy()
    gradient = 2 * x.T @ expected / len(x)
    np.testing.assert_allclose(y.detach().numpy(), expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(w.grad.numpy(), gradient, atol=1e-12, rtol=1e-12)
    versions = (platform.python_version(), torch.__version__.split("+")[0],
                pytest.__version__)
    record = {
        "python": versions[0], "pytorch": str(torch.__version__),
        "pytest": versions[2], "numpy": np.__version__, "matplotlib": version("matplotlib"),
        "platform": platform.platform(),
        "machine": platform.machine(), "executable": sys.executable,
        **version_context(versions),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "cpu_forward_backward": "PASS",
        "loss": loss.item(), "gradient_norm": w.grad.norm().item(),
        "max_gradient_error": float(np.max(np.abs(w.grad.numpy() - gradient))),
    }
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
