"""Unified 20-epoch reproduction driver for the six external SR baselines.

The upstream repositories are *not* trained with their own entry points: all six
are published for fastMRI/IXI HDF5 data and for x2 image SR.  Instead this
driver runs one baseline inside a common harness that feeds the frozen Work1
thick-slice protocol (see ``_shared/protocol.py``) on BraTS-GLI, keeping the
upstream network, its layers and its optimisation defaults.

Usage:
    python train_sr.py --method minet --epochs 20
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from _shared.dataset import CoronalPlaneDataset, load_split  # noqa: E402
from _shared.metrics import psnr, ssim  # noqa: E402
from methods.registry import AUDIT_NOTES, METHODS, build_model  # noqa: E402

# Optimiser/learning-rate defaults taken from each upstream training entry point.
# None of the upstream schedules decays inside the first 20 epochs (EDSR: epoch
# 200, MINet/SANet: epoch 40, DCAMSR/MC-CDic/A2-CDic: 2e5 iterations), so the
# learning rate is kept constant for this short reproduction run.
OPTIMIZER_SPECS: dict[str, dict[str, Any]] = {
    "edsr": {"name": "adam", "lr": 1e-4, "betas": (0.9, 0.999)},
    "minet": {"name": "rmsprop", "lr": 1e-4},
    "sanet": {"name": "rmsprop", "lr": 1e-4},
    "dcamsr": {"name": "adam", "lr": 2e-4, "betas": (0.9, 0.999)},
    "mccdic": {"name": "adam", "lr": 1e-4, "betas": (0.9, 0.99)},
    "a2cdic": {"name": "adam", "lr": 1e-4, "betas": (0.9, 0.99)},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce one external SR baseline on BraTS-GLI.")
    parser.add_argument("--method", required=True, choices=list(METHODS))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--samples-per-case", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.0, help="0 = upstream default for the method")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--amp", action="store_true", help="bf16 autocast")
    parser.add_argument("--val-every", type=int, default=2)
    parser.add_argument("--val-cases", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-cases", type=int, default=0, help="0 = whole training split")
    parser.add_argument("--out-root", default=str(PROJECT_ROOT / "runs"))
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader, CoronalPlaneDataset]:
    train_cases = load_split("train")
    val_cases = load_split("val")
    if args.train_cases:
        train_cases = train_cases[: args.train_cases]
    val_cases = val_cases[: args.val_cases]

    train_ds = CoronalPlaneDataset(
        train_cases,
        patch_size=args.patch_size,
        training=True,
        samples_per_case=args.samples_per_case,
        seed=args.seed,
    )
    val_ds = CoronalPlaneDataset(
        val_cases,
        patch_size=args.patch_size,
        training=False,
        samples_per_case=3,
        seed=args.seed + 1,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, val_loader, train_ds


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    scores: dict[str, list[float]] = {"psnr": [], "ssim": [], "lr_psnr": [], "lr_ssim": []}
    for batch in loader:
        lr = batch["lr"].to(device, non_blocking=True)
        ref = batch["ref"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)
        prediction = model(lr, ref)
        for index in range(hr.shape[0]):
            target = hr[index, 0].float().cpu().numpy()
            recon = prediction[index, 0].float().cpu().numpy()
            low = lr[index, 0].float().cpu().numpy()
            scores["psnr"].append(psnr(recon, target))
            scores["ssim"].append(ssim(recon, target))
            scores["lr_psnr"].append(psnr(low, target))
            scores["lr_ssim"].append(ssim(low, target))
    model.train()
    return {key: float(np.mean(values)) for key, values in scores.items()}


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(args.out_root) / args.method
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    model = build_model(args.method, patch_size=args.patch_size).to(device)
    n_params = int(sum(parameter.numel() for parameter in model.parameters()))
    spec = OPTIMIZER_SPECS[args.method]
    lr = float(args.lr) if args.lr > 0 else float(spec["lr"])
    if spec["name"] == "rmsprop":
        optimizer = torch.optim.RMSprop(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, betas=spec["betas"], weight_decay=args.weight_decay
        )

    train_loader, val_loader, train_ds = build_loaders(args)
    config = {
        "method": args.method,
        "args": vars(args),
        "parameters": n_params,
        "optimizer": {"name": spec["name"], "lr": lr, "betas": spec.get("betas")},
        "audit": AUDIT_NOTES[args.method],
        "train_cases": len(train_ds.cases),
        "samples_per_epoch": len(train_ds),
        "starting_epoch": 0,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    start_epoch = 0
    best = float("-inf")
    if args.resume and (run_dir / "last.pt").exists():
        state = torch.load(run_dir / "last.pt", map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + 1
        best = float(state.get("best", best))

    print(f"[{args.method}] params={n_params/1e6:.3f}M train_cases={len(train_ds.cases)} "
          f"steps/epoch={len(train_loader)} start_epoch={start_epoch}", flush=True)

    for epoch in range(start_epoch, args.epochs):
        train_ds.set_epoch(epoch)
        model.train()
        epoch_start = time.time()
        optimizer.zero_grad(set_to_none=True)
        running, seen, skipped = 0.0, 0, 0
        for step, batch in enumerate(train_loader):
            lr_image = batch["lr"].to(device, non_blocking=True)
            ref = batch["ref"].to(device, non_blocking=True)
            hr = batch["hr"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                prediction = model(lr_image, ref)
                loss = (prediction.float() - hr).abs().mean()
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                skipped += 1
                continue
            loss = loss / args.grad_accum
            loss.backward()
            if (step + 1) % args.grad_accum == 0:
                total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                if torch.isfinite(total_norm):
                    optimizer.step()
                else:
                    skipped += 1
                optimizer.zero_grad(set_to_none=True)
            running += float(loss.detach()) * args.grad_accum
            seen += 1
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss={running/max(seen,1):.4f}",
                      flush=True)
        torch.cuda.synchronize()
        epoch_seconds = time.time() - epoch_start
        peak_gb = torch.cuda.max_memory_allocated() / 1024 ** 3

        record: dict[str, Any] = {
            "epoch": epoch,
            "loss": running / max(seen, 1),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "seconds": epoch_seconds,
            "peak_gpu_gb": peak_gb,
            "skipped_steps": skipped,
        }
        if (epoch + 1) % args.val_every == 0 or epoch == args.epochs - 1:
            torch.cuda.empty_cache()
            value = evaluate(model, val_loader, device)
            record.update({f"val_{key}": val for key, val in value.items()})
            score = value["psnr"]
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "epoch": epoch, "best": best}, run_dir / "best.pt")
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best": best,
            },
            run_dir / "last.pt",
        )

    summary = {
        "method": args.method,
        "epochs": args.epochs,
        "parameters": n_params,
        "best_val_psnr": None if best == float("-inf") else best,
        "total_seconds": sum(
            json.loads(line)["seconds"]
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ),
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
        "audit": AUDIT_NOTES[args.method],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{args.method}] done: best_val_psnr={summary['best_val_psnr']}", flush=True)


if __name__ == "__main__":
    main()
