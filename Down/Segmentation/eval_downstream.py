"""Downstream evaluation of a frozen BraTS segmentation model across T2 variants.

Primary question: does the super-resolved T2 preserve the anatomy the segmentation network
relies on, without inventing (pseudo-)structure? Reported per region (WT / TC / ET):

  overlap       Dice, Surface Dice @1 mm, HD95
  detection     precision, recall, predicted/GT volume ratio
  hallucination false-positive volume, remote false-positive components/volume
                (blobs >= 50 mm^3 that have no true lesion within 2 voxels)
  empty GT      number of cases whose GT region is empty (excluded from overlap means)

Zero-shot protocol: the model is trained once on GT T2, frozen, and applied to gt / lr /
concat / addc / addcs T2. Paired Wilcoxon signed-rank tests are run against `gt`.

Usage:
    python eval_downstream.py --checkpoint <Ours>/outputs/downstream/segmentation/<run>/checkpoints/best.ckpt \
        --variants gt lr concat addc addcs --split test \
        --variant-root <Ours>/outputs/inference/brats1251_exports
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.data import DataLoader, list_data_collate
from monai.networks.nets import SegResNet
from scipy import stats

HERE = Path(__file__).resolve().parent              # .../Down/Segmentation
PROJECT_ROOT = Path(__file__).resolve().parents[2] / "Ours"   # 数据/输出/共享 src
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(HERE))

from downstream.seg_data import (  # noqa: E402
    BratsSegDataset,
    SPLIT_5FOLD_CSV,
    SPLIT_811_CSV,
    apply_variant,
    build_eval_transforms,
    load_case_index,
)
from downstream.seg_inference import aggregate_metrics, sliding_predict  # noqa: E402
from downstream.seg_metrics import case_metrics  # noqa: E402
from src.utils.io import ensure_dir  # noqa: E402

INPUT_CHANNELS = {"t2_only": 1, "t1ce_t2": 2}
REPORT_METRICS = (
    "dice_wt", "dice_tc", "dice_et", "dice_mean",
    "surface_dice_wt", "surface_dice_tc", "surface_dice_et", "surface_dice_mean",
    "hd95_wt", "hd95_tc", "hd95_et",
    "precision_wt", "recall_wt", "volume_ratio_wt",
    "fp_volume_mm3_wt", "fp_ratio_wt", "remote_fp_components_wt", "remote_fp_volume_mm3_wt",
)


def load_model(checkpoint: Path, input_mode: str, device: torch.device) -> tuple[torch.nn.Module, dict]:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    config = payload.get("args", {})
    model = SegResNet(
        spatial_dims=3,
        in_channels=INPUT_CHANNELS[input_mode],
        out_channels=3,
        init_filters=int(config.get("init_filters", 32)),
        dropout_prob=float(config.get("dropout", 0.1)),
        use_conv_final=True,
    ).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, payload


def evaluate_variant(
    model: torch.nn.Module,
    index: pd.DataFrame,
    input_mode: str,
    roi: tuple[int, int, int],
    sw_batch_size: int,
    overlap: float,
    device: torch.device,
) -> list[dict[str, float]]:
    loader = DataLoader(
        BratsSegDataset(index, build_eval_transforms(), input_mode),
        batch_size=1, shuffle=False, num_workers=4, pin_memory=True, collate_fn=list_data_collate,
    )
    rows: list[dict[str, float]] = []
    start = time.perf_counter()
    for position, batch in enumerate(loader, start=1):
        probabilities = sliding_predict(
            model, batch["image"].squeeze(0), roi, sw_batch_size=sw_batch_size, overlap=overlap,
        )
        row = case_metrics(probabilities, batch["label"].squeeze(0).cpu().numpy())
        row["case_id"] = str(batch["case_id"][0])
        rows.append(row)
        print(
            f"    {position}/{len(index)} {row['case_id']} dice_wt={row['dice_wt']:.4f} "
            f"dice_et={row['dice_et']:.4f} prec_wt={row['precision_wt']:.4f} "
            f"remote_fp={row['remote_fp_components_wt']:.0f}",
            flush=True,
        )
    print(f"    {len(rows)} cases in {(time.perf_counter() - start) / 60:.1f} min", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot segmentation evaluation on T2 variants.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input-mode", choices=sorted(INPUT_CHANNELS), default=None)
    parser.add_argument("--variants", nargs="+", default=["gt", "lr", "concat", "addc", "addcs"])
    parser.add_argument("--variant-root", default="outputs/inference/brats1251_exports")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--include-train", action="store_true", help="Also evaluate on the training split.")
    parser.add_argument("--split-protocol", default="811", choices=["811", "5fold"])
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--roi", type=int, nargs=3, default=[128, 128, 96])
    parser.add_argument("--sw-batch-size", type=int, default=2)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--out-dir", default="outputs/downstream/eval")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    model, payload = load_model(Path(args.checkpoint), args.input_mode or "t1ce_t2", device)
    epoch = payload.get("epoch")
    config = payload.get("args", {})
    print(f"[eval] ckpt={args.checkpoint} epoch={epoch} args={json.dumps(config)[:160]}", flush=True)

    split_csv = SPLIT_811_CSV if args.split_protocol == "811" else SPLIT_5FOLD_CSV
    roi = tuple(args.roi)
    tag = args.tag or f"{Path(args.checkpoint).parent.parent.name}_{args.split}"
    out_dir = ensure_dir(PROJECT_ROOT / args.out_dir / tag)

    all_rows: list[dict] = []
    variants_found, variants_skipped = [], []
    for variant in args.variants:
        for split in ([args.split, "train"] if args.include_train else [args.split]):
            index = load_case_index(split, split_csv=split_csv, fold=args.fold)
            if args.max_cases is not None and split == args.split:
                index = index.head(args.max_cases)
            try:
                index = apply_variant(index, variant, args.variant_root)
            except FileNotFoundError as error:
                print(f"[eval] skip {variant}/{split}: {error}", flush=True)
                variants_skipped.append(f"{variant}/{split}")
                continue
            print(f"[eval] variant={variant} split={split} cases={len(index)}", flush=True)
            rows = evaluate_variant(
                model, index, args.input_mode or "t1ce_t2", roi,
                args.sw_batch_size, args.overlap, device,
            )
            for row in rows:
                row["variant"] = variant
                row["split"] = split
            all_rows.extend(rows)
            variants_found.append(f"{variant}/{split}")

    if not all_rows:
        raise RuntimeError("No variant could be evaluated; check --variant-root and exports.")

    table = pd.DataFrame(all_rows)
    # per-case rows carry only per-region scores; add the region means used by the summary.
    for metric in ("dice", "surface_dice"):
        region_columns = [f"{metric}_{region}" for region in ("wt", "tc", "et")]
        if f"{metric}_mean" not in table.columns and all(column in table.columns for column in region_columns):
            table[f"{metric}_mean"] = table[region_columns].astype(float).mean(axis=1, skipna=True)
    table.to_csv(out_dir / "per_case.csv", index=False)

    summary_rows = []
    for (split, variant), group in table.groupby(["split", "variant"]):
        row = {"split": split, "variant": variant, "n_cases": len(group)}
        for metric in REPORT_METRICS:
            if metric not in group.columns:
                continue
            values = group[metric].astype(float).to_numpy()
            row[f"{metric}_mean"] = float(np.nanmean(values))
            row[f"{metric}_std"] = float(np.nanstd(values, ddof=1)) if np.isfinite(values).sum() > 1 else float("nan")
        for region in ("wt", "tc", "et"):
            if f"empty_gt_{region}" in group.columns:
                row[f"n_empty_gt_{region}"] = float(group[f"empty_gt_{region}"].sum())
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "summary.csv", index=False)

    for split in summary["split"].unique():
        subset = summary[summary["split"] == split]
        print(f"\n=== {split}: mean over cases ===")
        header = f"{'variant':>12s}" + "".join(f"{metric:>22s}" for metric in REPORT_METRICS[:8])
        print(header)
        for row in subset.itertuples():
            line = f"{row.variant:>12s}"
            for metric in REPORT_METRICS[:8]:
                line += f"{getattr(row, metric + '_mean'):>12.4f}±{getattr(row, metric + '_std'):<9.4f}"
            print(line)
        print(f"\n{'variant':>12s}" + "".join(f"{metric:>24s}" for metric in REPORT_METRICS[8:]))
        for row in subset.itertuples():
            line = f"{row.variant:>12s}"
            for metric in REPORT_METRICS[8:]:
                line += f"{getattr(row, metric + '_mean'):>12.4f}±{getattr(row, metric + '_std'):<9.4f}"
            print(line)

    print("\n=== paired Wilcoxon signed-rank vs gt (same cases) ===")
    print(f"{'split':>6s}{'variant':>13s}{'metric':>26s}{'delta':>10s}{'p':>10s}{'win/tie/loss':>16s}")
    for split in table["split"].unique():
        pivot = {
            variant: group.set_index("case_id")
            for variant, group in table[table["split"] == split].groupby("variant")
        }
        if "gt" not in pivot:
            continue
        gt = pivot["gt"]
        for variant, group in pivot.items():
            if variant == "gt":
                continue
            for metric in ("dice_wt", "dice_mean", "surface_dice_mean", "hd95_wt", "precision_wt",
                           "fp_ratio_wt", "remote_fp_components_wt"):
                common = gt.index.intersection(group.index)
                pair = pd.concat([gt.loc[common, metric], group.loc[common, metric]], axis=1).dropna()
                if len(pair) < 5:
                    continue
                delta = float(pair.iloc[:, 1].mean() - pair.iloc[:, 0].mean())
                p_value = float(stats.wilcoxon(pair.iloc[:, 1], pair.iloc[:, 0]).pvalue)
                wins = int((pair.iloc[:, 1] > pair.iloc[:, 0]).sum())
                losses = int((pair.iloc[:, 1] < pair.iloc[:, 0]).sum())
                ties = len(pair) - wins - losses
                print(f"{split:>6s}{variant:>13s}{metric:>26s}{delta:>10.4f}{p_value:>10.4f}"
                      f"{f'{wins}/{ties}/{losses}':>16s}")

    print(f"\n[eval] evaluated={variants_found} skipped={variants_skipped}")
    print(f"[eval] written -> {out_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
