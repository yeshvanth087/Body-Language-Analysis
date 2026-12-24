"""Phase 2 verification script for Python environment and core ML/CV libraries.

Usage (from project root):
    .venv\\Scripts\\python.exe tests\\test_environment.py
    .venv\\Scripts\\pytest.exe tests\\test_environment.py -v -s
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Callable, List, Tuple


def _check_python() -> str:
    in_venv = sys.prefix != sys.base_prefix
    if not in_venv:
        raise RuntimeError(f"Not running inside a virtual environment (prefix={sys.prefix})")
    return (
        f"Python {platform.python_version()} | "
        f"executable={sys.executable} | venv=ACTIVE"
    )


def _check_numpy() -> str:
    import numpy as np

    a = np.arange(9, dtype=np.float32).reshape(3, 3)
    assert float(np.trace(a)) == 12.0
    return f"numpy {np.__version__}"


def _check_pandas() -> str:
    import pandas as pd

    df = pd.DataFrame({"cls": ["clap", "wave"], "count": [70, 70]})
    assert int(df["count"].sum()) == 140
    return f"pandas {pd.__version__}"


def _check_scipy() -> str:
    import scipy
    import scipy.io  # needed for EMOTIC Annotations.mat (MATLAB v5)

    assert hasattr(scipy.io, "loadmat")
    return f"scipy {scipy.__version__} (scipy.io.loadmat available)"


def _check_sklearn() -> str:
    import numpy as np
    import sklearn
    from sklearn.metrics import accuracy_score

    score = accuracy_score(np.array([0, 1, 1]), np.array([0, 1, 1]))
    assert score == 1.0
    return f"scikit-learn {sklearn.__version__}"


def _check_opencv() -> str:
    import cv2
    import numpy as np

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert gray.shape == (64, 64)
    return f"opencv (cv2) {cv2.__version__}"


def _check_mediapipe() -> str:
    import mediapipe as mp

    has_solutions = hasattr(mp, "solutions")
    has_tasks = hasattr(mp, "tasks")
    if not (has_solutions or has_tasks):
        raise RuntimeError("Neither mediapipe.solutions nor mediapipe.tasks is available")
    apis = []
    if has_solutions:
        apis.append("solutions")
    if has_tasks:
        apis.append("tasks")
    return f"mediapipe {mp.__version__} (apis: {', '.join(apis)})"


def _check_pytorch_and_device() -> str:
    import torch
    import torchvision

    lines = [
        f"torch {torch.__version__} | torchvision {torchvision.__version__} | "
        f"CUDA build={torch.version.cuda}"
    ]

    # Always verify CPU fallback works.
    x_cpu = torch.randn(4, 4, device="cpu")
    assert (x_cpu @ x_cpu.T).shape == (4, 4)

    cuda_avail = torch.cuda.is_available()
    lines.append(f"CUDA Available: {cuda_avail}")

    if cuda_avail:
        gpu_name = torch.cuda.get_device_name(0)
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        free_b, total_b = torch.cuda.mem_get_info(0)
        free_gb = free_b / (1024 ** 3)
        lines.append(f"GPU: {gpu_name}")
        lines.append(f"Total VRAM: {total_gb:.2f} GB | Currently Free VRAM: {free_gb:.2f} GB")

        # Small tensor + FP16 AMP smoke check on GPU (minimal VRAM footprint).
        x_gpu = torch.randn(16, 16, device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16):
            y_gpu = x_gpu @ x_gpu.T
        assert y_gpu.is_cuda and y_gpu.shape == (16, 16)
        torch.cuda.synchronize()
        del x_gpu, y_gpu
        torch.cuda.empty_cache()
        lines.append("Active device check: GPU + FP16 AMP OK | CPU fallback OK")
    else:
        lines.append("Active device check: CPU fallback OK (no CUDA device active)")

    return " | ".join(lines)


def _check_supporting_libs() -> str:
    import matplotlib
    import PIL
    import tqdm
    import yaml

    return (
        f"PyYAML {yaml.__version__} | tqdm {tqdm.__version__} | "
        f"Pillow {PIL.__version__} | matplotlib {matplotlib.__version__}"
    )


def _check_ntu_module() -> str:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src import ntu_skeleton_preprocessing as ntu

    assert ntu.NUM_JOINTS == 25 and len(ntu.NTU60_ACTION_LABELS) == 60
    return "src.ntu_skeleton_preprocessing imported OK (25 joints, 60 labels)"


CHECKS: List[Tuple[str, Callable[[], str]]] = [
    ("Python & .venv", _check_python),
    ("NumPy", _check_numpy),
    ("Pandas", _check_pandas),
    ("SciPy", _check_scipy),
    ("Scikit-learn", _check_sklearn),
    ("OpenCV", _check_opencv),
    ("MediaPipe", _check_mediapipe),
    ("PyTorch & Device", _check_pytorch_and_device),
    ("Supporting Libs", _check_supporting_libs),
    ("NTU Preprocessing Module", _check_ntu_module),
]


def test_environment_all_checks() -> None:
    """Pytest entry point verifying every Phase 2 requirement."""
    failures: List[str] = []
    for name, fn in CHECKS:
        try:
            detail = fn()
            print(f"[PASS] {name}: {detail}")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{name}: {exc}")
            print(f"[FAIL] {name}: {exc}")
    assert not failures, "Environment checks failed:\n  - " + "\n  - ".join(failures)


def main() -> int:
    print("=== Body Language Analysis — Phase 2 Environment Verification ===")
    try:
        test_environment_all_checks()
    except AssertionError as exc:
        print(f"\nRESULT: FAIL\n{exc}")
        return 1
    print("\nRESULT: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
