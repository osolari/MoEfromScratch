"""Use the same PyTorch verifier in the checkpoint and the companion distribution."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1] / "book/saim"
    runpy.run_path(str(project / "tools/verify_dense_reference.py"), run_name="__main__")
