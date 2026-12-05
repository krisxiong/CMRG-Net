"""Sliding-window inference and NaN-aware metric aggregation for BraTS segmentation."""

from __future__ import annotations

import numpy as np
import torch
from monai.inferers import sliding_window_inference

from downstream.seg_metrics import REGIONS, case_metrics


def sliding_predict(
    model: torch.nn.Module,
    image: torch.Tensor,
    roi: tuple[int, int, int],
    sw_batch_size: int = 2,
    overlap: float = 0.5,
    amp: bool = True,
) -> np.ndarray:
    """Sigmoid probabilities for one volume; ``image`` has shape (C, H, W, D)."""

    model.eval()
    device = next(model.parameters()).device
    image = image.to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
        logits = sliding_window_inference(
            image.unsqueeze(0),
            roi,
            sw_batch_size,
            model,
            overlap=overlap,
            mode="gaussian",
            padding_mode="replicate",
        )
    return torch.sigmoid(logits.float()).squeeze(0).cpu().numpy()


def aggregate_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    """Mean over cases ignoring NaNs, plus coverage counts for empty-GT regions."""

    metrics: dict[str, float] = {}
    keys = [key for key in rows[0] if key != "case_id"]
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=float)
        finite = values[np.isfinite(values)]
        metrics[key] = float(finite.mean()) if finite.size else float("nan")
    for name in REGIONS:
        metrics[f"n_valid_{name.lower()}"] = float(np.isfinite([row[f"dice_{name.lower()}"] for row in rows]).sum())
        metrics[f"n_empty_gt_{name.lower()}"] = float(np.sum([row[f"empty_gt_{name.lower()}"] for row in rows]))
    metrics["dice_mean"] = float(np.nanmean([metrics[f"dice_{name.lower()}"] for name in REGIONS]))
    metrics["surface_dice_mean"] = float(np.nanmean([metrics[f"surface_dice_{name.lower()}"] for name in REGIONS]))
    return metrics


def evaluate_loader(
    model: torch.nn.Module,
    loader,
    roi: tuple[int, int, int],
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    sw_batch_size: int = 2,
    overlap: float = 0.5,
    amp: bool = True,
    max_cases: int | None = None,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Run sliding-window inference over a validation loader and aggregate the metrics."""

    rows: list[dict[str, float]] = []
    for position, batch in enumerate(loader, start=1):
        probabilities = sliding_predict(
            model, batch["image"].squeeze(0), roi,
            sw_batch_size=sw_batch_size, overlap=overlap, amp=amp,
        )
        target = batch["label"].squeeze(0).cpu().numpy()
        row = case_metrics(probabilities, target, spacing=spacing)
        row["case_id"] = str(batch["case_id"][0])
        rows.append(row)
        if max_cases is not None and position >= max_cases:
            break
    if not rows:
        raise RuntimeError("Validation loader produced no cases.")
    return aggregate_metrics(rows), rows
