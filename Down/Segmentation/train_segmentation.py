"""Train a MONAI SegResNet 3D BraTS segmentation model on a patient-grouped split.

The reference model is trained on clean (GT) T2 + native T1CE. It is the baseline every
degraded / super-resolved T2 variant is later compared against (eval_downstream.py).

Usage:
    python train_segmentation.py --input-mode t1ce_t2 --epochs 50
    python train_segmentation.py --input-mode t2_only  --epochs 50
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from monai.losses import DiceFocalLoss
from monai.networks.nets import SegResNet

HERE = Path(__file__).resolve().parent              # .../Down/Segmentation
PROJECT_ROOT = Path(__file__).resolve().parents[2] / "Ours"   # 数据/输出/共享 src
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(HERE))

from downstream.seg_data import (  # noqa: E402
    SPLIT_5FOLD_CSV,
    SPLIT_811_CSV,
    build_train_loader,
    build_val_loader,
)
from downstream.seg_inference import evaluate_loader  # noqa: E402
from src.utils.io import ensure_dir  # noqa: E402

INPUT_CHANNELS = {"t2_only": 1, "t1ce_t2": 2}
LOG_METRICS = (
    "dice_wt", "dice_tc", "dice_et", "dice_mean",
    "surface_dice_mean", "hd95_wt", "hd95_et",
    "precision_wt", "recall_wt", "fp_ratio_wt", "remote_fp_components_wt",
)


def build_scheduler(optimizer: torch.optim.Optimizer, epochs: int, warmup: int):
    if warmup <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    warm = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=warmup)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs - warmup, 1), eta_min=1e-6)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, cosine], milestones=[warmup])


def main() -> None:
    parser = argparse.ArgumentParser(description="MONAI SegResNet training on BraTS 2023 GLI.")
    parser.add_argument("--input-mode", choices=sorted(INPUT_CHANNELS), default="t1ce_t2")
    parser.add_argument("--split", default="811", choices=["811", "5fold"], help="Split protocol.")
    parser.add_argument("--fold", type=int, default=None, help="Validation fold for the 5-fold protocol.")
    parser.add_argument("--variant", default="gt", help="T2 variant for training (gt for the reference model).")
    parser.add_argument("--variant-root", default=None, help="Root of LR / SR exports when variant != gt.")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patch", type=int, nargs=3, default=[128, 128, 96])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--samples-per-case", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--init-filters", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=12.0)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--cache-rate", type=float, default=0.0, help="Fraction of cases cached in RAM (0 disables).")
    parser.add_argument("--val-every", type=int, default=10)
    parser.add_argument("--val-max-cases", type=int, default=None)
    parser.add_argument("--roi", type=int, nargs=3, default=[128, 128, 96])
    parser.add_argument("--sw-batch-size", type=int, default=2)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-cases", type=int, default=None, help="Smoke-test cap on training cases.")
    parser.add_argument("--output-root", default="outputs/downstream/segmentation")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    if args.split == "5fold" and args.fold is None:
        parser.error("--split 5fold requires --fold")
    split_csv = SPLIT_811_CSV if args.split == "811" else SPLIT_5FOLD_CSV

    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tag = args.tag or f"{args.split}{'' if args.fold is None else f'_f{args.fold}'}_{args.input_mode}_{args.variant}"
    run_dir = ensure_dir(PROJECT_ROOT / args.output_root / tag)
    checkpoints = ensure_dir(run_dir / "checkpoints")
    config = {key: value for key, value in vars(args).items()}
    config["split_csv"] = str(split_csv)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    progress = (run_dir / "progress.log").open("a", encoding="utf-8")
    history = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")

    patch = tuple(args.patch)
    roi = tuple(args.roi)
    train_loader, train_index = build_train_loader(
        "train", args.input_mode, patch, args.batch_size, args.samples_per_case,
        args.num_workers, args.cache_rate, args.seed,
        split_csv=split_csv, fold=args.fold, variant=args.variant,
        variant_root=args.variant_root, max_cases=args.max_train_cases,
    )
    val_loader, val_index = build_val_loader(
        "val", args.input_mode, num_workers=2,
        split_csv=split_csv, fold=args.fold, variant=args.variant,
        variant_root=args.variant_root, max_cases=args.val_max_cases,
    )
    print(
        f"[seg] split={args.split} fold={args.fold} variant={args.variant} input={args.input_mode} "
        f"train={len(train_index)} val={len(val_index)} patch={patch} device={device.type}",
        flush=True,
    )

    model = SegResNet(
        spatial_dims=3,
        in_channels=INPUT_CHANNELS[args.input_mode],
        out_channels=3,
        init_filters=args.init_filters,
        dropout_prob=args.dropout,
        use_conv_final=True,
    ).to(device)
    loss_fn = DiceFocalLoss(
        sigmoid=True, squared_pred=True, include_background=True, batch=True, gamma=2.0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_scheduler(optimizer, args.epochs, args.warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_score = -1.0
    start_all = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.perf_counter()
        running, steps = 0.0, 0
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = loss_fn(model(image), label)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            steps += 1
        scheduler.step()
        train_loss = running / max(steps, 1)
        elapsed = time.perf_counter() - start

        line = (
            f"epoch={epoch}/{args.epochs} train_loss={train_loss:.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e} sec={elapsed:.0f} "
            f"eta={(args.epochs - epoch) * elapsed / 3600:.1f}h"
        )
        print("[seg] " + line, flush=True)
        progress.write("[seg] " + line + "\n")
        progress.flush()

        if epoch % args.val_every != 0 and epoch != args.epochs:
            torch.save({"model": model.state_dict(), "epoch": epoch, "args": config}, checkpoints / "last.ckpt")
            continue

        metrics, rows = evaluate_loader(
            model, val_loader, roi, sw_batch_size=args.sw_batch_size, overlap=args.overlap,
        )
        val_line = " ".join(f"val_{key}={metrics[key]:.4f}" for key in LOG_METRICS)
        val_line += f" n_empty_et={int(metrics['n_empty_gt_et'])} sec={time.perf_counter() - start - elapsed:.0f}"
        print("[seg] " + val_line, flush=True)
        progress.write("[seg] " + val_line + "\n")
        progress.flush()
        history.write(json.dumps({"epoch": epoch, "train_loss": train_loss, **metrics}) + "\n")
        history.flush()

        payload = {"model": model.state_dict(), "epoch": epoch, "metrics": metrics, "args": config}
        torch.save(payload, checkpoints / "last.ckpt")
        score = metrics["dice_mean"]
        if np.isfinite(score) and score > best_score:
            best_score = score
            torch.save(payload, checkpoints / "best.ckpt")
            print(f"[seg] new best dice_mean={best_score:.4f} @ epoch {epoch}", flush=True)

    total = (time.perf_counter() - start_all) / 3600
    print(f"[seg] finished in {total:.2f}h best_dice_mean={best_score:.4f} run={run_dir}", flush=True)
    progress.close()
    history.close()


if __name__ == "__main__":
    main()
