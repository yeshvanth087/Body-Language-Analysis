"""Phase 6: LSTM-based human action recognition on extracted body movement sequences.

Trains separate experimental pipelines for UCF101 and HMDB51 with:
  - Automatic CUDA detection, live free-VRAM preflight check & CPU fallback
  - FP16 mixed precision (AMP) when running on CUDA
  - Configurable batch size, sequence length, hidden size, layers, dropout
  - Strict train/val/test split integrity (no group/clip leakage, train-only scaler)
  - Best-validation checkpoint saving (`.pt`)
  - Evaluation metrics: Accuracy, Precision, Recall, F1 (macro & weighted)
  - Confusion matrix & training curve visualizations
  - Side-by-side UCF101 vs HMDB51 comparison report & limitations summary

Usage:
    .venv\\Scripts\\python.exe src\\action_recognition.py --dataset both
    .venv\\Scripts\\python.exe src\\action_recognition.py --dataset ucf101 --epochs 35 --batch-size 16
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
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import interaction_features as ife  # noqa: E402

LOGGER = logging.getLogger("action_recognition")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DROP_FEATURE_COLS = frozenset({"frame_index"})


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


def select_device(min_free_vram_gb: float = 0.6, requested: str = "auto") -> Tuple[torch.device, Dict[str, object]]:
    """Select CUDA only when available and free VRAM meets threshold; else fall back to CPU."""
    info: Dict[str, object] = {
        "cuda_available": torch.cuda.is_available(),
        "requested": requested,
        "selected": "cpu",
        "gpu_name": None,
        "total_vram_gb": 0.0,
        "free_vram_gb": 0.0,
        "use_amp": False,
    }

    if requested == "cpu":
        return torch.device("cpu"), info

    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            free_gb = free_b / (1024 ** 3)
            total_gb = total_b / (1024 ** 3)
            info["gpu_name"] = gpu_name
            info["total_vram_gb"] = round(total_gb, 2)
            info["free_vram_gb"] = round(free_gb, 2)

            if free_gb >= min_free_vram_gb or requested == "cuda":
                info["selected"] = "cuda"
                info["use_amp"] = True
                return torch.device("cuda"), info
            LOGGER.warning(
                "Free VRAM (%.2f GB) < minimum required (%.2f GB); falling back to CPU.",
                free_gb,
                min_free_vram_gb,
            )
        except RuntimeError as exc:
            LOGGER.warning("CUDA query failed (%s); falling back safely to CPU.", exc)

    return torch.device("cpu"), info


def estimate_lstm_vram_mb(
    input_dim: int,
    hidden_size: int,
    num_layers: int,
    num_classes: int,
    batch_size: int,
    seq_len: int,
    bidirectional: bool = True,
) -> float:
    """Rough VRAM estimate (MB) incl. CUDA context, weights, AdamW states & activations."""
    dirs = 2 if bidirectional else 1
    params = input_dim * hidden_size  # input projection
    for layer in range(num_layers):
        in_d = hidden_size if layer == 0 else hidden_size * dirs
        params += dirs * 4 * (in_d * hidden_size + hidden_size * hidden_size + 2 * hidden_size)
    params += hidden_size * dirs * 2 * num_classes
    model_opt_mb = (params * 16) / (1024 ** 2)  # weights + grad + m + v (FP32)
    act_mb = (batch_size * seq_len * hidden_size * dirs * num_layers * 8) / (1024 ** 2)
    cuda_context_mb = 450.0  # typical Windows WDDM PyTorch context
    return round(cuda_context_mb + model_opt_mb + act_mb, 1)


def pad_or_resample_sequence(seq: np.ndarray, target_len: int) -> Tuple[np.ndarray, int]:
    """Pad shorter sequences with zeros (returning valid length) or uniformly sample longer ones."""
    t_len, feat_dim = seq.shape
    if t_len == 0:
        return np.zeros((target_len, feat_dim), dtype=np.float32), 0
    if t_len == target_len:
        return seq.astype(np.float32, copy=True), target_len
    if t_len < target_len:
        out = np.zeros((target_len, feat_dim), dtype=np.float32)
        out[:t_len] = seq
        return out, t_len
    indices = np.linspace(0, t_len - 1, target_len, dtype=int)
    return seq[indices].astype(np.float32, copy=True), target_len


def load_manifest_sequences(
    manifest_csv: Path,
    target_seq_len: int = 24,
    min_detection_rate: float = 0.0,
) -> Dict[str, object]:
    """Load sequences, labels, group IDs, and split flags from a subset manifest CSV."""
    df = pd.read_csv(manifest_csv)
    if min_detection_rate > 0:
        df = df[df["detection_rate"] >= min_detection_rate].reset_index(drop=True)

    classes = sorted(df["class_label"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}

    sequences: List[np.ndarray] = []
    lengths: List[int] = []
    labels: List[int] = []
    splits: List[str] = []
    groups: List[str] = []
    stems: List[str] = []
    kept_feature_names: Optional[List[str]] = None

    for _, row in df.iterrows():
        npz_path = Path(row["npz_path"])
        if not npz_path.is_file():
            LOGGER.warning("Skipping missing feature NPZ: %s", npz_path)
            continue
        arr = np.load(npz_path, allow_pickle=False)
        raw_seq = arr["sequence_features"].astype(np.float32)
        feat_names = [str(n) for n in arr["feature_names"]]
        keep_idx = [i for i, n in enumerate(feat_names) if n not in DROP_FEATURE_COLS]
        if kept_feature_names is None:
            kept_feature_names = [feat_names[i] for i in keep_idx]

        filtered = np.nan_to_num(raw_seq[:, keep_idx], nan=0.0, posinf=0.0, neginf=0.0)
        fixed, valid_len = pad_or_resample_sequence(filtered, target_seq_len)
        sequences.append(fixed)
        lengths.append(valid_len)
        labels.append(class_to_idx[row["class_label"]])
        splits.append(str(row["split"]))
        groups.append(str(row["group_id"]))
        stems.append(str(row["video_stem"]))

    preprocess_mode = "squash"
    if "preprocess_mode" in df.columns and not df["preprocess_mode"].dropna().empty:
        preprocess_mode = str(df["preprocess_mode"].dropna().iloc[0])
    with_interactions = False
    if "with_interactions" in df.columns and not df["with_interactions"].dropna().empty:
        with_interactions = bool(df["with_interactions"].dropna().iloc[0])
    if kept_feature_names and ife.schema_requires_interactions(kept_feature_names):
        with_interactions = True

    return {
        "X": np.stack(sequences, axis=0),
        "lengths": np.array(lengths, dtype=np.int64),
        "y": np.array(labels, dtype=np.int64),
        "splits": np.array(splits),
        "groups": np.array(groups),
        "stems": np.array(stems),
        "classes": classes,
        "feature_names": kept_feature_names or [],
        "preprocess_mode": preprocess_mode,
        "with_interactions": with_interactions,
    }


def split_train_val_leak_free(
    train_indices: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Carve a validation set out of `train_indices` strictly respecting group boundaries."""
    rng = np.random.default_rng(seed)
    tr_out: List[int] = []
    val_out: List[int] = []

    for cls_id in sorted(np.unique(y[train_indices]).tolist()):
        cls_idx = train_indices[y[train_indices] == cls_id]
        cls_groups = sorted(set(groups[cls_idx].tolist()))
        rng.shuffle(cls_groups)
        n_val_g = max(1, int(round(len(cls_groups) * val_ratio))) if len(cls_groups) > 1 else 0
        val_g = set(cls_groups[:n_val_g])
        for i in cls_idx:
            if groups[i] in val_g:
                val_out.append(int(i))
            else:
                tr_out.append(int(i))

    return np.array(sorted(tr_out), dtype=np.int64), np.array(sorted(val_out), dtype=np.int64)


def fit_apply_scaler(
    X: np.ndarray,
    lengths: np.ndarray,
    train_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize features using mean/std computed ONLY over valid frames of `train_idx`."""
    valid_rows = [X[i, : lengths[i]] for i in train_idx if lengths[i] > 0]
    stacked = np.concatenate(valid_rows, axis=0)
    mean = stacked.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = stacked.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std)

    X_norm = np.zeros_like(X, dtype=np.float32)
    for i in range(X.shape[0]):
        L = int(lengths[i])
        if L > 0:
            X_norm[i, :L] = np.clip((X[i, :L] - mean) / std, -8.0, 8.0)
    return X_norm, mean, std


class SequenceDataset(Dataset):
    """PyTorch Dataset returning `(sequence, valid_length, label)`."""

    def __init__(
        self,
        X: np.ndarray,
        lengths: np.ndarray,
        y: np.ndarray,
        augment: bool = False,
        jitter: float = 0.04,
        frame_drop: float = 0.12,
        feat_drop: float = 0.0,
        temporal_shift: bool = False,
    ):
        self.X = X.astype(np.float32)
        self.lengths = lengths.astype(np.int64)
        self.y = y.astype(np.int64)
        self.augment = augment
        self.jitter = float(jitter)
        self.frame_drop = float(frame_drop)
        self.feat_drop = float(feat_drop)
        self.temporal_shift = bool(temporal_shift)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        seq = self.X[idx].copy()
        L = int(self.lengths[idx])
        if self.augment and L > 0:
            # Optional random temporal sub-crop resampled back to L for pace/phase invariance.
            if self.temporal_shift and L > 6 and np.random.rand() < 0.5:
                k = int(np.random.randint(max(4, int(L * 0.7)), L + 1))
                start = int(np.random.randint(0, L - k + 1))
                cropped = seq[start : start + k]
                seq[:L] = cropped[np.linspace(0, k - 1, L, dtype=int)]
            # Gaussian jitter + optional feature dropout + random frame dropout prevent
            # overfitting and stop the network from exploiting low pose detection shortcuts.
            if self.jitter > 0:
                seq[:L] += np.random.normal(0.0, self.jitter, size=seq[:L].shape).astype(np.float32)
            if self.feat_drop > 0:
                fmask = np.random.rand(seq.shape[1]) < self.feat_drop
                seq[:L, fmask] = 0.0
            if self.frame_drop > 0:
                drop_mask = np.random.rand(L) < self.frame_drop
                if drop_mask.any() and not drop_mask.all():
                    seq[:L][drop_mask] = 0.0
        return torch.from_numpy(seq), L, int(self.y[idx])


class ActionLSTM(nn.Module):
    """Compact VRAM-friendly LSTM classifier with masked mean+max temporal pooling."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(out_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, num_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        out, _ = self.lstm(h)  # (B, T, D)

        t_len = out.size(1)
        device = out.device
        time_ids = torch.arange(t_len, device=device).unsqueeze(0)
        mask = time_ids < lengths.clamp(min=1).to(device).unsqueeze(1)  # (B, T)
        mask_f = mask.unsqueeze(-1).type_as(out)

        mean_pool = (out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        neg_inf = torch.finfo(out.dtype).min
        max_pool = out.masked_fill(~mask.unsqueeze(-1), neg_inf).max(dim=1).values
        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return self.classifier(pooled)


class ActionBiGRU(nn.Module):
    """Compact regularized BiGRU classifier with masked mean+max temporal pooling."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_size: int = 96,
        num_layers: int = 1,
        dropout: float = 0.45,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(out_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, num_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        out, _ = self.gru(h)
        t_len = out.size(1)
        device = out.device
        time_ids = torch.arange(t_len, device=device).unsqueeze(0)
        mask = time_ids < lengths.clamp(min=1).to(device).unsqueeze(1)
        mask_f = mask.unsqueeze(-1).type_as(out)
        mean_pool = (out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        neg_inf = torch.finfo(out.dtype).min
        max_pool = out.masked_fill(~mask.unsqueeze(-1), neg_inf).max(dim=1).values
        return self.classifier(torch.cat([mean_pool, max_pool], dim=-1))


def build_action_model(
    arch: str,
    input_dim: int,
    num_classes: int,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.4,
    bidirectional: bool = True,
) -> nn.Module:
    """Instantiate either `ActionLSTM` (default, legacy-compatible) or `ActionBiGRU`."""
    kind = str(arch or "lstm").lower()
    if kind == "bigru":
        return ActionBiGRU(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        )
    if kind == "lstm":
        return ActionLSTM(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        )
    raise ValueError(f"Unsupported action model arch: {arch}")


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_n = 0
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    ctx = torch.enable_grad() if is_train else torch.inference_mode()
    with ctx:
        for xb, lb, yb in loader:
            xb = xb.to(device, non_blocking=(device.type == "cuda"))
            lb = torch.as_tensor(lb, dtype=torch.long, device=device)
            yb = torch.as_tensor(yb, dtype=torch.long, device=device)

            if is_train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            if use_amp and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(xb, lb)
                    loss = criterion(logits, yb)
            else:
                logits = model(xb, lb)
                loss = criterion(logits, yb)

            if is_train and optimizer is not None:
                if scaler is not None and use_amp and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

            bs = yb.size(0)
            total_loss += float(loss.item()) * bs
            total_n += bs
            all_preds.append(logits.argmax(dim=1).detach().cpu().numpy())
            all_targets.append(yb.detach().cpu().numpy())

    avg_loss = total_loss / max(total_n, 1)
    return avg_loss, np.concatenate(all_targets), np.concatenate(all_preds)


def plot_training_curves(history: Dict[str, List[float]], title: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    fig.suptitle(title, fontsize=12, fontweight="bold")

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], label="Val Acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: Sequence[str],
    title: str,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float32), np.maximum(row_sums, 1))

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(classes, fontsize=9)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title, fontsize=11, fontweight="bold")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.0f}%)", ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _fit_temperature_scaling(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    """Fit a scalar softmax temperature strictly on validation logits to calibrate confidence."""
    model.eval()
    logits_list: List[torch.Tensor] = []
    targets_list: List[torch.Tensor] = []
    with torch.inference_mode():
        for xb, lb, yb in val_loader:
            xb = xb.to(device)
            lb = torch.as_tensor(lb, dtype=torch.long, device=device)
            yb = torch.as_tensor(yb, dtype=torch.long, device=device)
            logits_list.append(model(xb, lb).float().cpu())
            targets_list.append(yb.cpu())
    if not logits_list:
        return 1.0
    logits_cat = torch.cat(logits_list, dim=0)
    targets_cat = torch.cat(targets_list, dim=0)
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.7, 3.5, 57):
        nll = float(torch.nn.functional.cross_entropy(logits_cat / float(t), targets_cat).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 3)


def _compute_val_energy_p95(
    model: nn.Module,
    val_loader: DataLoader,
    temperature: float,
    device: torch.device,
) -> Optional[float]:
    """Compute the 95th-percentile free energy `-logsumexp(logits/T)` on validation data."""
    model.eval()
    energies: List[np.ndarray] = []
    safe_t = max(0.1, float(temperature))
    with torch.inference_mode():
        for xb, lb, _ in val_loader:
            xb = xb.to(device)
            lb = torch.as_tensor(lb, dtype=torch.long, device=device)
            scaled = model(xb, lb).float().cpu() / safe_t
            en = -(torch.logsumexp(scaled, dim=1).numpy())
            energies.append(en)
    if not energies:
        return None
    return round(float(np.percentile(np.concatenate(energies), 95)), 3)


def train_and_evaluate(
    dataset_name: str,
    manifest_csv: Path,
    models_dir: Path,
    results_dir: Path,
    seq_len: int = 24,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.4,
    bidirectional: bool = True,
    batch_size: int = 16,
    epochs: int = 40,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    label_smoothing: float = 0.08,
    min_detection_rate: float = 0.0,
    patience: int = 12,
    val_ratio: float = 0.2,
    seed: int = 42,
    requested_device: str = "auto",
    select_by: str = "loss",
    arch: str = "lstm",
    jitter: float = 0.04,
    frame_drop: float = 0.12,
    feat_drop: float = 0.0,
    temporal_shift: bool = False,
) -> Dict[str, object]:
    """Run one complete, leak-free train/val/test LSTM experiment for `dataset_name`."""
    seed_everything(seed)
    data = load_manifest_sequences(manifest_csv, target_seq_len=seq_len, min_detection_rate=min_detection_rate)
    X: np.ndarray = data["X"]  # type: ignore[assignment]
    lengths: np.ndarray = data["lengths"]  # type: ignore[assignment]
    y: np.ndarray = data["y"]  # type: ignore[assignment]
    splits: np.ndarray = data["splits"]  # type: ignore[assignment]
    groups: np.ndarray = data["groups"]  # type: ignore[assignment]
    classes: List[str] = data["classes"]  # type: ignore[assignment]
    feature_names: List[str] = data["feature_names"]  # type: ignore[assignment]
    preprocess_mode: str = str(data.get("preprocess_mode", "squash"))
    with_interactions: bool = bool(data.get("with_interactions", False))

    raw_train_idx = np.where(splits == "train")[0]
    test_idx = np.where(splits == "test")[0]

    # Assert zero group leakage between train and test.
    overlap = set(groups[raw_train_idx].tolist()) & set(groups[test_idx].tolist())
    if overlap:
        raise RuntimeError(f"Train/test group leakage detected in {dataset_name}: {overlap}")

    train_idx, val_idx = split_train_val_leak_free(raw_train_idx, y, groups, val_ratio=val_ratio, seed=seed)
    val_test_overlap = set(groups[val_idx].tolist()) & set(groups[test_idx].tolist())
    assert not val_test_overlap, "Val/test leakage detected!"

    # Standardize strictly using training split statistics.
    X_norm, mean, std = fit_apply_scaler(X, lengths, train_idx)

    input_dim = X_norm.shape[2]
    num_classes = len(classes)
    est_vram_mb = estimate_lstm_vram_mb(
        input_dim, hidden_size, num_layers, num_classes, batch_size, seq_len, bidirectional
    )
    device, dev_info = select_device(min_free_vram_gb=max(0.6, est_vram_mb / 1024.0), requested=requested_device)
    use_amp = bool(dev_info["use_amp"]) and device.type == "cuda"

    LOGGER.info(
        "[%s] Classes=%d | train=%d val=%d test=%d | seq_len=%d feat_dim=%d | est_VRAM=%.1f MB | device=%s (AMP=%s)",
        dataset_name,
        num_classes,
        len(train_idx),
        len(val_idx),
        len(test_idx),
        seq_len,
        input_dim,
        est_vram_mb,
        device.type,
        use_amp,
    )

    train_loader = DataLoader(
        SequenceDataset(
            X_norm[train_idx],
            lengths[train_idx],
            y[train_idx],
            augment=True,
            jitter=jitter,
            frame_drop=frame_drop,
            feat_drop=feat_drop,
            temporal_shift=temporal_shift,
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(SequenceDataset(X_norm[val_idx], lengths[val_idx], y[val_idx], augment=False), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(SequenceDataset(X_norm[test_idx], lengths[test_idx], y[test_idx], augment=False), batch_size=batch_size, shuffle=False)

    # Balanced inverse-frequency class weights computed ONLY on training split.
    cls_counts = np.bincount(y[train_idx], minlength=num_classes).astype(np.float32)
    cls_weights = np.where(cls_counts > 0, cls_counts.sum() / (num_classes * np.maximum(cls_counts, 1.0)), 1.0)
    weight_tensor = torch.tensor(cls_weights, dtype=torch.float32, device=device)

    model = build_action_model(
        arch=arch,
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        bidirectional=bidirectional,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_score = (-1.0, float("-inf")) if select_by == "f1" else (float("-inf"), -1.0)
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        tr_loss, tr_y, tr_p = _run_epoch(model, train_loader, criterion, device, use_amp, optimizer, scaler)
        va_loss, va_y, va_p = _run_epoch(model, val_loader, criterion, device, use_amp)
        scheduler.step()

        tr_acc = float(accuracy_score(tr_y, tr_p))
        va_acc = float(accuracy_score(va_y, va_p))
        _, _, va_f1_mac, _ = precision_recall_fscore_support(va_y, va_p, average="macro", zero_division=0)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        cand = (float(va_f1_mac), -va_loss) if select_by == "f1" else (-va_loss, va_acc)
        if cand > best_val_score:
            best_val_score = cand
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            LOGGER.info(
                "[%s] Epoch %02d/%02d | tr_loss=%.3f tr_acc=%.3f | val_loss=%.3f val_acc=%.3f",
                dataset_name, epoch, epochs, tr_loss, tr_acc, va_loss, va_acc,
            )

        if no_improve >= patience and epoch >= 12:
            LOGGER.info("[%s] Early stopping at epoch %d (best epoch=%d).", dataset_name, epoch, best_epoch)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    temperature = _fit_temperature_scaling(model, val_loader, device)
    val_energy_p95 = _compute_val_energy_p95(model, val_loader, temperature, device)
    LOGGER.info(
        "[%s] Fitted validation calibration: T=%.3f | val_energy_p95=%s | arch=%s | preprocess=%s",
        dataset_name, temperature, val_energy_p95, arch, preprocess_mode,
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / f"action_lstm_{dataset_name}.pt"
    torch.save(
        {
            "dataset": dataset_name,
            "model_state_dict": model.state_dict(),
            "classes": classes,
            "feature_names": feature_names,
            "scaler_mean": mean,
            "scaler_std": std,
            "temperature": temperature,
            "val_energy_p95": val_energy_p95,
            "preprocess_mode": preprocess_mode,
            "with_interactions": with_interactions,
            "hyperparams": {
                "arch": str(arch).lower(),
                "input_dim": input_dim,
                "num_classes": num_classes,
                "hidden_size": hidden_size,
                "num_layers": num_layers,
                "dropout": dropout,
                "bidirectional": bidirectional,
                "seq_len": seq_len,
            },
            "best_epoch": best_epoch,
        },
        ckpt_path,
    )

    test_loss, y_true, y_pred = _run_epoch(model, test_loader, criterion, device, use_amp)
    acc = float(accuracy_score(y_true, y_pred))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    cls_report = classification_report(y_true, y_pred, target_names=classes, output_dict=True, zero_division=0)

    out_dir = results_dir / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cm_path = out_dir / "confusion_matrix.png"
    curve_path = out_dir / "training_curves.png"
    plot_confusion_matrix(cm, classes, f"{dataset_name.upper()} LSTM — Confusion Matrix (acc={acc*100:.1f}%)", cm_path)
    plot_training_curves(history, f"{dataset_name.upper()} LSTM — Training & Validation", curve_path)

    peak_vram_mb = 0.0
    if device.type == "cuda":
        peak_vram_mb = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1)
        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.empty_cache()

    metrics: Dict[str, object] = {
        "dataset": dataset_name,
        "classes": classes,
        "split_counts": {"train": int(len(train_idx)), "val": int(len(val_idx)), "test": int(len(test_idx))},
        "device": dev_info,
        "estimated_vram_mb": est_vram_mb,
        "peak_torch_allocated_mb": peak_vram_mb,
        "best_epoch": best_epoch,
        "epochs_run": len(history["train_loss"]),
        "test_loss": round(test_loss, 4),
        "accuracy": round(acc, 4),
        "precision_macro": round(float(p_mac), 4),
        "recall_macro": round(float(r_mac), 4),
        "f1_macro": round(float(f1_mac), 4),
        "precision_weighted": round(float(p_wt), 4),
        "recall_weighted": round(float(r_wt), 4),
        "f1_weighted": round(float(f1_wt), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "checkpoint_path": str(ckpt_path),
        "confusion_matrix_path": str(cm_path),
        "training_curves_path": str(curve_path),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    LOGGER.info(
        "[%s] TEST | acc=%.3f | prec_macro=%.3f rec_macro=%.3f f1_macro=%.3f | peak_torch_VRAM=%.1f MB | saved -> %s",
        dataset_name, acc, p_mac, r_mac, f1_mac, peak_vram_mb, ckpt_path,
    )
    return metrics


def write_comparison_report(results: Sequence[Dict[str, object]], results_dir: Path) -> Path:
    rows = []
    for r in results:
        rows.append({
            "dataset": r["dataset"],
            "train": r["split_counts"]["train"],  # type: ignore[index]
            "val": r["split_counts"]["val"],  # type: ignore[index]
            "test": r["split_counts"]["test"],  # type: ignore[index]
            "classes": len(r["classes"]),  # type: ignore[arg-type]
            "best_epoch": r["best_epoch"],
            "accuracy": r["accuracy"],
            "precision_macro": r["precision_macro"],
            "recall_macro": r["recall_macro"],
            "f1_macro": r["f1_macro"],
            "f1_weighted": r["f1_weighted"],
            "peak_torch_mb": r["peak_torch_allocated_mb"],
            "device": r["device"]["selected"],  # type: ignore[index]
        })
    comp_df = pd.DataFrame(rows)
    comp_csv = results_dir / "comparison.csv"
    comp_df.to_csv(comp_csv, index=False)

    md_lines = [
        "# Phase 6 Comparison — LSTM Action Recognition (UCF101 vs HMDB51)",
        "",
        "| Dataset | Classes | Train / Val / Test | Device | Best Epoch | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | F1 (Weighted) | Peak PyTorch VRAM (MB) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        md_lines.append(
            f"| **{str(row['dataset']).upper()}** | {row['classes']} | "
            f"{row['train']} / {row['val']} / {row['test']} | {row['device']} | "
            f"{row['best_epoch']} | **{row['accuracy']:.4f}** | {row['precision_macro']:.4f} | "
            f"{row['recall_macro']:.4f} | {row['f1_macro']:.4f} | {row['f1_weighted']:.4f} | "
            f"{row['peak_torch_mb']:.1f} |"
        )

    md_lines.extend([
        "",
        "## Split & Leakage Prevention",
        "- **UCF101:** Split strictly by video group ID (`gXX` in `v_<Class>_gXX_cYY.avi`); validation carved from training groups only.",
        "- **HMDB51:** Official **Split 1** (`testTrainMulti_7030_splits/*_test_split1.txt`: `1=train`, `2=test`, `0=unused`); validation carved strictly from training clips.",
        "- **Scaler:** Feature mean/std computed **only** on valid frames of the training split.",
        "",
        "## Key Limitations",
        "- Small initial subsets (5 classes each) are meant for rapid pipeline validation and baseline benchmarking on 4 GB VRAM, not final SOTA numbers.",
        "- MediaPipe single-person 2D/pseudo-3D pose detection struggles on tight close-ups, heavy occlusion, multi-person scenes (`hug`), and fast motion blur (`JumpingJack`, `Drumming`).",
        "- No RGB appearance cues (e.g., punching bag, drum kit, fencing foil, facial smile) are passed to this pose-only LSTM; adding optical/RGB features or NTU 3D skeletons (Phases 7–10) directly addresses this.",
        "- UCF101 official `ucfTrainTestlist` splits are not in the workspace; grouped `gXX` splits were used instead.",
    ])

    md_path = results_dir / "comparison_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    LOGGER.info("Saved comparison report -> %s", md_path)
    return md_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 6: Train & evaluate separate LSTM action recognition models.")
    parser.add_argument("--dataset", choices=["ucf101", "hmdb51", "both"], default="both")
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.08)
    parser.add_argument("--min-det-rate", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--select-by", choices=["loss", "f1"], default="loss")
    parser.add_argument("--arch", choices=["lstm", "bigru"], default="lstm")
    parser.add_argument("--jitter", type=float, default=0.04)
    parser.add_argument("--frame-drop", type=float, default=0.12)
    parser.add_argument("--feat-drop", type=float, default=0.0)
    parser.add_argument("--temporal-shift", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    setup_logging(PROJECT_ROOT / "results" / "logs" / "action_recognition.log")

    models_dir = PROJECT_ROOT / "models"
    results_dir = PROJECT_ROOT / "results" / "action_recognition"
    targets = ["ucf101", "hmdb51"] if args.dataset == "both" else [args.dataset]

    all_metrics: List[Dict[str, object]] = []
    for ds in targets:
        manifest = PROJECT_ROOT / "extracted_features" / "manifests" / f"lstm_subset_{ds}.csv"
        if not manifest.is_file():
            raise FileNotFoundError(
                f"Subset manifest not found: {manifest}. Run src/prepare_action_subset.py first."
            )
        metrics = train_and_evaluate(
            dataset_name=ds,
            manifest_csv=manifest,
            models_dir=models_dir,
            results_dir=results_dir,
            seq_len=args.seq_len,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            min_detection_rate=args.min_det_rate,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            patience=args.patience,
            requested_device=args.device,
            seed=args.seed,
            select_by=args.select_by,
            arch=args.arch,
            jitter=args.jitter,
            frame_drop=args.frame_drop,
            feat_drop=args.feat_drop,
            temporal_shift=args.temporal_shift,
        )
        all_metrics.append(metrics)

    if len(all_metrics) >= 2:
        write_comparison_report(all_metrics, results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
