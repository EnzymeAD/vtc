from pathlib import Path
import subprocess
import sys

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason="CUDA is required")
@pytest.mark.parametrize("script", [
    "01-vector-add.py",
    "02-fused-softmax.py",
    "03-matrix-multiplication.py",
    "04-low-memory-dropout.py",
    "05-layer-norm.py",
    "06-fused-attention.py",
])
def test_forward_tutorial(script):
    # Isolate each standalone workload, including its Triton allocator and JIT state.
    subprocess.run([sys.executable, Path(__file__).with_name(script)], check=True)
