"""Separate NTU RGB+D 60 skeleton-based action recognition pipeline.

Uses our read-only `src/ntu_skeleton_preprocessing.py` module to load `.skeleton`
sequences directly from `datasets/NTU_RGBD/nturgb+d_skeletons/` without modifying
original files.

Defaults for RTX 3050 (4 GB VRAM):
  - 10 body-language-relevant NTU actions (expandable to all 60 via `--all-actions`)
  - Official Cross-Subject (XSub) train/test subject split (zero leakage!)
  - Lightweight 2-layer BiGRU + temporal pooling over normalized 3D joints + velocity
  - FP16 AMP on CUDA with automatic CPU fallback and live free-VRAM check

Usage:
    .venv\\Scripts\\python.exe src\\ntu_recognition.py --per-class 100 --epochs 30
    .venv\\Scripts\\python.exe src\\ntu_recognition.py --all-actions --per-class 0 --epochs 50
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import ntu_skeleton_preprocessing as ntu  # noqa: E402

LOGGER = logging.getLogger("ntu_recognition")

# 10 body-language-relevant NTU RGB+D 60 actions (1-indexed A001..A060).
DEFAULT_NTU_ACTIONS: Tuple[int, ...] = (
    8,   # sitting down
    9,   # standing up
    10,  # clapping
    22,  # cheer up
    23,  # hand waving
    31,  # pointing to something
    34,  # rub two hands together
    35,  # nod head/bow
    36,  # shake head
    40,  # cross hands in front (say stop)
)


def setup_logging(log_file: Optional[Path] = None) -> logging.Logger:
    LOGGER.setLevel(logging.INFO)
    if LOGGER.handlers:
        return LOGGER
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    LOGGER.addHandler(console)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        LOGGER.addHandler(fh)
    return LOGGER


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(min_free_vram_gb: float = 0.5, requested: str = "auto") -> Tuple[torch.device, Dict[str, object]]:
    info: Dict[str, object] = {
        "cuda_available": torch.cuda.is_available(),
        "selected": "cpu",
        "gpu_name": None,
        "free_vram_gb": 0.0,
        "use_amp": False,
    }
    if requested == "cpu":
        return torch.device("cpu"), info
    if torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info(0)
            free_gb = free_b / (1024 ** 3)
            info.update({"gpu_name": torch.cuda.get_device_name(0), "free_vram_gb": round(free_gb, 2)})
            if free_gb >= min_free_vram_gb or requested == "cuda":
                info["selected"] = "cuda"
                info["use_amp"] = True
                return torch.device("cuda"), info
        except RuntimeError as exc:
            LOGGER.warning("CUDA query failed (%s); falling back safely to CPU.", exc)
    return torch.device("cpu"), info


def build_or_load_subset_cache(
    skeletons_dir: Path,
    cache_path: Path,
    action_ids: Sequence[int] = DEFAULT_NTU_ACTIONS,
    per_class: int = 100,
    target_frames: int = 48,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Preprocess selected NTU `.skeleton` files into a cached `.npz` (read-only originals)."""
    if cache_path.is_file():
        LOGGER.info("Loading cached NTU subset -> %s", cache_path)
        loaded = np.load(cache_path, allow_pickle=False)
        return {k: loaded[k] for k in loaded.files}

    rng = np.random.default_rng(seed)
    action_to_idx = {a: i for i, a in enumerate(action_ids)}
    class_names = [f"A{a:03d}_{ntu.NTU60_ACTION_LABELS[a]}" for a in action_ids]

    tensors: List[np.ndarray] = []
    labels: List[int] = []
    is_train: List[int] = []
    subjects: List[int] = []
    skipped_empty = 0

    for aid in action_ids:
        pattern = f"*A{aid:03d}.skeleton"
        candidates = sorted(skeletons_dir.glob(pattern))
        # Filter tiny empty files early to save parsing time.
        candidates = [p for p in candidates if p.stat().st_size >= 500]
        if per_class > 0 and len(candidates) > per_class:
            # Sample deterministically balancing train/test subjects.
            perm = rng.permutation(len(candidates))
            candidates = [candidates[i] for i in sorted(perm[:per_class].tolist())]

        kept_cls = 0
        for fp in candidates:
            res = ntu.preprocess_sequence(
                fp,
                target_frames=target_frames,
                max_bodies=1,  # primary body sufficient for single-person gestures
                align_shoulders=True,
                include_velocity=True,
                gcn_layout=False,  # (T, M=1, V=25, C=6)
            )
            if res["is_empty"] or res["data"] is None:
                skipped_empty += 1
                continue
            arr = res["data"][:, 0, :, :]  # type: ignore[index]  # (T, 25, 6)
            flat = arr.reshape(target_frames, -1).astype(np.float32)  # (T, 150)
            tensors.append(flat)
            labels.append(action_to_idx[aid])
            is_train.append(1 if res["xsub_split"] == "train" else 0)
            subjects.append(int(res["subject"]))  # type: ignore[arg-type]
            kept_cls += 1

        LOGGER.info("NTU A%03d (%s): loaded %d sequences", aid, ntu.NTU60_ACTION_LABELS[aid], kept_cls)

    data = {
        "X": np.stack(tensors, axis=0),
        "y": np.array(labels, dtype=np.int64),
        "xsub_is_train": np.array(is_train, dtype=np.int8),
        "subjects": np.array(subjects, dtype=np.int64),
        "classes": np.array(class_names),
        "action_ids": np.array(action_ids, dtype=np.int64),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **data)
    LOGGER.info(
        "Saved NTU subset cache (%d sequences, skipped_empty=%d) -> %s",
        len(tensors), skipped_empty, cache_path,
    )
    return data


class NTUSkeletonDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, augment: bool = False) -> None:
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        seq = self.X[idx].copy()
        if self.augment:
            seq += np.random.normal(0.0, 0.02, size=seq.shape).astype(np.float32)
        return torch.from_numpy(seq), int(self.y[idx])


class NTUSkeletonBiGRU(nn.Module):
    """Compact VRAM-friendly BiGRU for normalized 25-joint 3D skeletons + velocity."""

    def __init__(self, input_dim: int, num_classes: int, hidden_size: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size * 4),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(self.proj(x))  # (B, T, 2H)
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=-1)
        return self.head(pooled)


def plot_confusion_matrix(cm: np.ndarray, classes: Sequence[str], title: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    short_names = [c[:18] for c in classes]
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8.4, 7.2))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(short_names)))
    ax.set_yticks(range(len(short_names)))
    ax.set_xticklabels(short_names, rotation=38, ha="right", fontsize=8)
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=11, fontweight="bold")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            c = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=c, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def train_and_evaluate_ntu(
    skeletons_dir: Path,
    cache_path: Path,
    models_dir: Path,
    results_dir: Path,
    action_ids: Sequence[int] = DEFAULT_NTU_ACTIONS,
    per_class: int = 100,
    target_frames: int = 48,
    batch_size: int = 32,
    epochs: int = 30,
    lr: float = 1e-3,
    seed: int = 42,
    requested_device: str = "auto",
) -> Dict[str, object]:
    seed_everything(seed)
    data = build_or_load_subset_cache(
        skeletons_dir=skeletons_dir,
        cache_path=cache_path,
        action_ids=action_ids,
        per_class=per_class,
        target_frames=target_frames,
        seed=seed,
    )
    X: np.ndarray = data["X"]
    y: np.ndarray = data["y"]
    xsub_train = data["xsub_is_train"].astype(bool)
    subjects: np.ndarray = data["subjects"]
    classes = [str(c) for c in data["classes"]]

    train_idx = np.where(xsub_train)[0]
    test_idx = np.where(~xsub_train)[0]
    # Assert official Cross-Subject disjointness.
    assert not (set(subjects[train_idx].tolist()) & set(subjects[test_idx].tolist()))

    # Carve leak-free val split from training subjects.
    train_subjects = sorted(set(subjects[train_idx].tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(train_subjects)
    val_sub_set = set(train_subjects[: max(1, len(train_subjects) // 5)])
    val_mask = np.array([subjects[i] in val_sub_set for i in train_idx], dtype=bool)
    val_idx = train_idx[val_mask]
    tr_idx = train_idx[~val_mask]

    # Train-only feature standardization.
    flat_tr = X[tr_idx].reshape(-1, X.shape[-1])
    mean = flat_tr.mean(axis=0).astype(np.float32)
    std = np.where(flat_tr.std(axis=0) < 1e-6, 1.0, flat_tr.std(axis=0)).astype(np.float32)
    X_norm = np.clip((X - mean) / std, -8.0, 8.0)

    device, dev_info = select_device(requested=requested_device)
    use_amp = bool(dev_info["use_amp"]) and device.type == "cuda"
    LOGGER.info(
        "NTU XSub training | classes=%d | train=%d val=%d test=%d | T=%d F=%d | device=%s (AMP=%s)",
        len(classes), len(tr_idx), len(val_idx), len(test_idx),
        X.shape[1], X.shape[2], device.type, use_amp,
    )

    tr_loader = DataLoader(NTUSkeletonDataset(X_norm[tr_idx], y[tr_idx], augment=True), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(NTUSkeletonDataset(X_norm[val_idx], y[val_idx]), batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(NTUSkeletonDataset(X_norm[test_idx], y[test_idx]), batch_size=batch_size, shuffle=False)

    model = NTUSkeletonBiGRU(input_dim=X.shape[2], num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    def eval_loader(loader: DataLoader) -> Tuple[float, np.ndarray, np.ndarray]:
        model.eval()
        tl, tn, yt_l, yp_l = 0.0, 0, [], []
        with torch.inference_mode():
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                if use_amp and device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = model(xb)
                        loss = criterion(logits, yb)
                else:
                    logits = model(xb)
                    loss = criterion(logits, yb)
                tl += float(loss.item()) * yb.size(0)
                tn += yb.size(0)
                yt_l.append(yb.cpu().numpy())
                yp_l.append(logits.argmax(1).cpu().numpy())
        return tl / max(tn, 1), np.concatenate(yt_l), np.concatenate(yp_l)

    best_acc = -1.0
    best_epoch = 0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            if use_amp and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
        scheduler.step()

        va_loss, vy, vp = eval_loader(va_loader)
        va_acc = float(accuracy_score(vy, vp))
        if va_acc >= best_acc:
            best_acc = va_acc
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            LOGGER.info("Epoch %02d/%02d | val_loss=%.3f val_acc=%.3f", ep, epochs, va_loss, va_acc)

    if best_state is not None:
        model.load_state_dict(best_state)

    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / "ntu_skeleton_net.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": classes,
        "action_ids": [int(a) for a in action_ids],
        "input_dim": int(X.shape[2]),
        "target_frames": int(X.shape[1]),
        "scaler_mean": mean,
        "scaler_std": std,
        "best_epoch": best_epoch,
    }, ckpt_path)

    test_loss, ty, tp = eval_loader(te_loader)
    acc = float(accuracy_score(ty, tp))
    pm, rm, f1m, _ = precision_recall_fscore_support(ty, tp, average="macro", zero_division=0)
    cm = confusion_matrix(ty, tp, labels=list(range(len(classes))))

    results_dir.mkdir(parents=True, exist_ok=True)
    cm_path = results_dir / "confusion_matrix.png"
    plot_confusion_matrix(cm, classes, f"NTU RGB+D XSub BiGRU — Confusion Matrix (acc={acc*100:.1f}%)", cm_path)

    peak_mb = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    if device.type == "cuda":
        torch.cuda.empty_cache()

    metrics = {
        "protocol": "Cross-Subject (XSub) official disjoint subjects",
        "classes": classes,
        "split_counts": {"train": int(len(tr_idx)), "val": int(len(val_idx)), "test": int(len(test_idx))},
        "device": dev_info,
        "peak_torch_allocated_mb": peak_mb,
        "best_epoch": best_epoch,
        "test_loss": round(test_loss, 4),
        "accuracy": round(acc, 4),
        "precision_macro": round(float(pm), 4),
        "recall_macro": round(float(rm), 4),
        "f1_macro": round(float(f1m), 4),
        "confusion_matrix": cm.tolist(),
        "checkpoint_path": str(ckpt_path),
        "confusion_matrix_path": str(cm_path),
    }
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    LOGGER.info(
        "NTU TEST (XSub) | acc=%.4f | prec=%.4f rec=%.4f f1=%.4f | peak_VRAM=%.1f MB | saved -> %s",
        acc, pm, rm, f1m, peak_mb, ckpt_path,
    )
    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train separate NTU RGB+D 60 skeleton recognition model.")
    parser.add_argument("--per-class", type=int, default=100, help="0 uses all available sequences per class.")
    parser.add_argument("--all-actions", action="store_true", help="Use all 60 NTU classes (recommended on Colab).")
    parser.add_argument("--target-frames", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    setup_logging(PROJECT_ROOT / "results" / "logs" / "ntu_recognition.log")
    actions = tuple(range(1, 61)) if args.all_actions else DEFAULT_NTU_ACTIONS
    tag = "all60" if args.all_actions else f"sub{len(actions)}_p{args.per_class}"
    train_and_evaluate_ntu(
        skeletons_dir=PROJECT_ROOT / "datasets" / "NTU_RGBD" / "nturgb+d_skeletons",
        cache_path=PROJECT_ROOT / "extracted_features" / "ntu60" / f"ntu_{tag}.npz",
        models_dir=PROJECT_ROOT / "models",
        results_dir=PROJECT_ROOT / "results" / "ntu_recognition",
        action_ids=actions,
        per_class=args.per_class,
        target_frames=args.target_frames,
        batch_size=args.batch_size,
        epochs=args.epochs,
        requested_device=args.device,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
