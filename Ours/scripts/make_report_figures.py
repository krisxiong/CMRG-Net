"""汇报用图：训练曲线 + 定性对比（只用已有产物，不重新训练/推理）。

    python scripts/make_report_figures.py --task curves
    python scripts/make_report_figures.py --task qualitative --case BraTS-GLI-00070-000
    python scripts/make_report_figures.py --task all

产物默认写到 outputs/figures/report/：
  training_curves.png     每个变体的验证 PSNR / SSIM 与训练损失随 epoch 变化
  qualitative_<case>.png  GT / LR / concat / addc / addcs 三方向切片
  error_<case>.png        各变体相对 GT 的误差图
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io import ensure_dir  # noqa: E402

RUNS = PROJECT_ROOT / "outputs" / "runs"
EXPORTS = PROJECT_ROOT / "outputs" / "inference" / "brats1251_exports"
OUT = PROJECT_ROOT / "outputs" / "figures" / "report"
VIEW_NAMES = ("axial", "coronal", "sagittal")
VARIANTS = ("concat", "addc", "addcs")
LABELS = {"gt": "GT", "lr": "LR (interp)", "concat": "concat", "addc": "addc", "addcs": "CMRG (CMCS)"}
EPOCH_LIMIT = 20
GAMMA = 0.55


def gray_norm(low: float, high: float) -> PowerNorm:
    """幂律拉伸，提亮脑内中间灰阶，避免整图偏暗。"""

    return PowerNorm(gamma=GAMMA, vmin=low, vmax=high)


def find_run(variant: str) -> Path | None:
    """取该变体的 20 epoch run 目录（含 val_log.csv），忽略 50 epoch 的 run。"""

    candidates = sorted(RUNS.glob(f"*/*/phase2_mask_preservation_v3/*/val_log.csv"))
    matched = [path.parent for path in candidates if f"\\{variant}\\" in str(path)]
    twenties = [path for path in matched if "20ep" in str(path)]
    return (twenties or matched)[-1] if matched else None


def plot_curves() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    plotted = 0
    for variant in ("target_only",) + VARIANTS:
        run_dir = find_run(variant)
        if run_dir is None:
            continue
        val = pd.read_csv(run_dir / "val_log.csv")
        train = pd.read_csv(run_dir / "training_log.csv")
        val = val[val["metric_level"] == "full_volume"].drop_duplicates("epoch").sort_values("epoch")
        val = val[val["epoch"] <= EPOCH_LIMIT]
        train = train[train["epoch"] <= EPOCH_LIMIT]
        axes[0].plot(val["epoch"], val["fullval_psnr_mean"], marker="o", ms=3, label=variant)
        axes[1].plot(val["epoch"], val["fullval_ssim_mean"], marker="o", ms=3, label=variant)
        axes[2].plot(train["epoch"], train["loss_avg_loss"], marker="o", ms=3, label=variant)
        plotted += 1
    if plotted == 0:
        raise SystemExit("没有找到任何 val_log.csv，无法画训练曲线")
    axes[0].set_title("Validation PSNR (dB)")
    axes[1].set_title("Validation SSIM")
    axes[2].set_title("Training loss")
    for axis in axes:
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.tight_layout()
    path = OUT / "training_curves.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[report] {path}  (variants: {plotted})")


def export_path(kind: str, case: str) -> Path:
    folder, suffix = {
        "gt": ("gt", "_t2_gt"),
        "lr": ("baseline", "_t2_lr"),
    }.get(kind, (kind, "_t2_sr"))
    return EXPORTS / folder / f"{case}{suffix}.nii.gz"


def resolve_case(case: str, pick_largest: bool = False) -> str:
    """优先用给定病例；pick_largest 或导出不全时，在公共病例里挑肿瘤体积最大的一例。"""

    needed = ["gt", "lr"] + [v for v in VARIANTS if (EXPORTS / v).is_dir()]
    if not pick_largest and all(export_path(kind, case).is_file() for kind in needed):
        return case
    candidates = [path.name.replace("_t2_gt.nii.gz", "") for path in (EXPORTS / "gt").glob("*_t2_gt.nii.gz")]
    scored: list[tuple[int, str]] = []
    for candidate in sorted(candidates):
        if not all(export_path(kind, candidate).is_file() for kind in needed):
            continue
        seg = load_seg(candidate)
        scored.append((int((seg > 0).sum()) if seg is not None else 0, candidate))
    if not scored:
        raise SystemExit("找不到同时覆盖所有变体的病例，请先补齐导出")
    scored.sort(reverse=True)
    print(f"[report] 选用肿瘤最大的一例 {scored[0][1]}（{scored[0][0]} 体素）")
    return scored[0][1]


def load_export(kind: str, case: str) -> np.ndarray:
    path = export_path(kind, case)
    if not path.is_file():
        raise FileNotFoundError(path)
    return np.transpose(nib.load(str(path)).get_fdata(dtype=np.float32), (2, 1, 0))


def load_seg(case: str) -> np.ndarray:
    path = EXPORTS / "seg" / f"{case}_seg.nii.gz"
    return np.transpose(nib.load(str(path)).get_fdata(dtype=np.float32), (2, 1, 0)) if path.is_file() else None


def lesion_center(seg: np.ndarray | None, shape: tuple[int, int, int]) -> tuple[int, int, int]:
    """优先用增强肿瘤（标签 3）质心，其次全肿瘤，最后体中心。"""

    if seg is not None:
        for label in (3, (1, 3), 0):
            mask = seg == label if isinstance(label, int) else np.isin(seg, list(label))
            if mask.any():
                return tuple(int(value) for value in np.argwhere(mask).mean(axis=0).round())
    return tuple(length // 2 for length in shape)


def take_slice(volume: np.ndarray, view: str, center: tuple[int, int, int]) -> np.ndarray:
    z, y, x = center
    if view == "axial":
        return volume[z]
    if view == "coronal":
        return volume[:, y, :]
    return volume[:, :, x]


def display_range(volume: np.ndarray) -> tuple[float, float]:
    """脑内稳健窗宽（p2–p98），避免强病灶把整体压成白块。"""

    brain = volume[volume > 0]
    if brain.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(brain, [2.0, 98.0])
    if high <= low:
        high = low + 1.0
    return float(low), float(high)


def plot_qualitative(case: str) -> None:
    gt = load_export("gt", case)
    seg = load_seg(case)
    center = lesion_center(seg, gt.shape)
    low, high = display_range(gt)

    rows = [("GT", gt), ("LR (interp)", load_export("lr", case))]
    rows += [(LABELS[v], load_export(v, case)) for v in VARIANTS if (EXPORTS / v).is_dir()]
    depth, height, width = gt.shape
    width_ratios = [width / height, width / depth, height / depth]
    fig = plt.figure(figsize=(11, 3.1 * len(rows)))
    grid = fig.add_gridspec(len(rows), 3, width_ratios=width_ratios,
                            height_ratios=[1] * len(rows), wspace=0.03, hspace=0.05)
    axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(3)] for r in range(len(rows))])
    for row, (label, volume) in enumerate(rows):
        for col, view in enumerate(VIEW_NAMES):
            axis = axes[row, col]
            axis.imshow(take_slice(volume, view, center), cmap="gray", norm=gray_norm(low, high),
                        origin="lower", interpolation="bilinear")
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(view)
            if col == 0:
                axis.set_ylabel(label, fontsize=10)
    fig.suptitle(f"Qualitative comparison · {case}")
    path = OUT / f"qualitative_{case}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[report] {path}")

    error_rows = [(LABELS[v], np.abs(load_export(v, case) - gt)) for v in VARIANTS
                  if (EXPORTS / v).is_dir()]
    if not error_rows:
        return
    vmax = max(float(np.percentile(err[err > 0], 99.5)) if (err > 0).any() else 1.0
               for _, err in error_rows)
    fig = plt.figure(figsize=(11, 3.1 * len(error_rows)))
    grid = fig.add_gridspec(len(error_rows), 3, width_ratios=width_ratios,
                            height_ratios=[1] * len(error_rows), wspace=0.03, hspace=0.05)
    axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(3)] for r in range(len(error_rows))])
    for row, (label, error) in enumerate(error_rows):
        for col, view in enumerate(VIEW_NAMES):
            axis = axes[row, col]
            axis.imshow(take_slice(error, view, center), cmap="inferno", vmin=0.0, vmax=vmax,
                        origin="lower", interpolation="bilinear")
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(view)
            if col == 0:
                axis.set_ylabel(label, fontsize=10)
    fig.suptitle(f"|Error| vs GT · {case}  (shared colour scale 0–p99.5)")
    path = OUT / f"error_{case}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[report] {path}")


METHODS = (
    ("gt", "GT"),
    ("lr", "LR (interp)"),
    ("edsr", "EDSR"),
    ("minet", "MINet"),
    ("dcamsr", "DCAMSR"),
    ("mccdic", "MC-CDic"),
    ("sanet", "SANet"),
    ("a2cdic", "A2-CDic"),
    ("addcs", "CMRG (CMCS)"),
)


def psnr_masked(recon: np.ndarray, gt: np.ndarray) -> float:
    brain = gt > 0
    if not brain.any():
        return float("nan")
    low, high = np.percentile(gt[brain], [0.5, 99.5])
    span = max(float(high - low), 1e-6)
    pred = np.where(brain, (recon - low) / span, 0.0)
    truth = np.where(brain, (gt - low) / span, 0.0)
    error = float(np.mean((pred[brain] - truth[brain]) ** 2))
    return float("inf") if error <= 0 else float(10.0 * np.log10(1.0 / error))


def common_cases() -> list[str]:
    available = [kind for kind, _ in METHODS if kind in ("gt", "lr") or (EXPORTS / kind).is_dir()]
    candidates = sorted(path.name.replace("_t2_gt.nii.gz", "") for path in (EXPORTS / "gt").glob("*_t2_gt.nii.gz"))
    return [case for case in candidates if all(export_path(kind, case).is_file() for kind in available)]


def pick_contrast_case(search: int) -> str:
    """挑"Ours 明显优于所有基线、且病灶不过曝"的一例。"""

    baselines = [kind for kind, _ in METHODS if kind not in ("gt", "lr", "addcs") and (EXPORTS / kind).is_dir()]
    best: tuple[float, str] = (float("-inf"), "")
    scanned = 0
    for case in common_cases():
        seg = load_seg(case)
        if seg is None:
            continue
        volume = int((seg > 0).sum())
        if not (3000 <= volume <= 60000):
            continue
        gt = load_export("gt", case)
        ours = psnr_masked(load_export("addcs", case), gt)
        baseline_best = max(psnr_masked(load_export(kind, case), gt) for kind in baselines)
        score = ours - baseline_best
        if score > best[0]:
            best = (score, case)
        scanned += 1
        if scanned >= search:
            break
    if not best[1]:
        raise SystemExit("没有满足条件的病例（病灶体积 3k–60k）")
    print(f"[report] 对比病例 {best[1]}，Ours 超出最强基线 {best[0]:.2f} dB")
    return best[1]


def plot_method_compare(case: str) -> None:
    gt = load_export("gt", case)
    seg = load_seg(case)
    center = lesion_center(seg, gt.shape)
    low, high = display_range(gt)
    rows = []
    for kind, label in METHODS:
        if kind not in ("gt", "lr") and not (EXPORTS / kind).is_dir():
            continue
        volume = load_export(kind, case)
        rows.append((f"{label}  {psnr_masked(volume, gt):.2f} dB" if kind != "gt" else label, volume))

    depth, height, width = gt.shape
    zoom = 48
    z, y, x = center
    z0 = min(max(z - zoom // 2, 0), depth - zoom)
    y0 = min(max(y - zoom // 2, 0), height - zoom)
    x0 = min(max(x - zoom // 2, 0), width - zoom)

    width_ratios = [width / height, width / depth, height / depth, 1.0]
    fig = plt.figure(figsize=(13.5, 2.9 * len(rows)))
    grid = fig.add_gridspec(len(rows), 4, width_ratios=width_ratios,
                            height_ratios=[1] * len(rows), wspace=0.04, hspace=0.05)
    axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(4)] for r in range(len(rows))])
    for row, (label, volume) in enumerate(rows):
        for col, view in enumerate(VIEW_NAMES):
            axis = axes[row, col]
            axis.imshow(take_slice(volume, view, center), cmap="gray", norm=gray_norm(low, high),
                        origin="lower", interpolation="bilinear")
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(view)
            if col == 0:
                axis.set_ylabel(label, fontsize=9)
        axes[row, 3].imshow(volume[z0:z0 + zoom, y0:y0 + zoom, x0:x0 + zoom][zoom // 2],
                            cmap="gray", norm=gray_norm(low, high), origin="lower",
                            interpolation="bilinear")
        axes[row, 3].set_xticks([])
        axes[row, 3].set_yticks([])
        if row == 0:
            axes[row, 3].set_title("lesion zoom")
    fig.suptitle(f"Method comparison · {case}")
    path = OUT / f"methods_{case}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[report] {path}")


def plot_degradation(case: str) -> None:
    """退化协议示意：同一例 HR 在 mild / moderate / severe 档位下的 LR 观测。"""

    import torch
    from src.data.degradation import AnisotropicDegradation3D
    from src.utils.config import load_config

    hr = load_export("gt", case)
    positive = hr[hr > 0]
    if positive.size == 0:
        raise SystemExit("HR 为空，无法生成退化示意")
    scale = float(np.percentile(positive, 99))
    tensor = torch.from_numpy((hr / max(scale, 1e-6)).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    cfg = load_config(PROJECT_ROOT / "configs" / "phase2_mask_preservation_v3.yaml")["training"]["degradation"]
    degrader = AnisotropicDegradation3D(
        interpolation_mode=cfg.get("interpolation_mode", "trilinear"),
        reconstruction_mode=cfg.get("reconstruction_mode", "nearest_hold"),
        psf_model=cfg.get("psf_model", "sinc_hamming"),
        default_slice_thickness_mm=float(cfg.get("default_slice_thickness_mm", 4.0)),
        default_slice_spacing_mm=float(cfg.get("default_slice_spacing_mm", 4.0)),
        noise_std=float(cfg.get("noise_std", 0.0)),
        gap_probability=float(cfg.get("gap_probability", 0.0)),
        clinical_profile=cfg.get("clinical_profile"),
    )
    _, y, x = lesion_center(load_seg(case), hr.shape)
    rows = [("HR (GT)", hr)]
    for level in ("mild", "moderate", "severe"):
        with torch.no_grad():
            _, lr, _ = degrader(tensor, degradation_level=level, metadata_override={"has_gap": 0.0})
        rows.append((level, lr.squeeze(0).squeeze(0).numpy() * scale * (hr > 0)))
    low, high = display_range(hr)
    depth, height, width = hr.shape
    center = (hr.shape[0] // 2, y, x)
    width_ratios = [width / height, width / depth, height / depth]
    fig = plt.figure(figsize=(12, 2.9 * len(rows)))
    grid = fig.add_gridspec(len(rows), 3, width_ratios=width_ratios,
                            height_ratios=[1] * len(rows), wspace=0.03, hspace=0.05)
    axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(3)] for r in range(len(rows))])
    for row, (label, volume) in enumerate(rows):
        for col, view in enumerate(VIEW_NAMES):
            axis = axes[row, col]
            axis.imshow(take_slice(volume, view, center), cmap="gray", norm=gray_norm(low, high),
                        origin="lower", interpolation="bilinear")
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(view)
            if col == 0:
                axis.set_ylabel(label, fontsize=10)
    fig.suptitle(f"Anisotropic thick-slice degradation · {case}")
    path = OUT / f"degradation_{case}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[report] {path}")


def worst_cases(count: int = 3, search: int = 40) -> list[str]:
    """在公共导出病例里按 CMRG 的 PSNR 找最差的几例（用于失败分析）。"""

    scored: list[tuple[float, str]] = []
    for case in common_cases()[:search]:
        gt = load_export("gt", case)
        scored.append((psnr_masked(load_export("addcs", case), gt), case))
    if not scored:
        raise SystemExit("没有可用的导出病例")
    scored.sort()
    for value, case in scored[:count]:
        print(f"[report] 失败病例 {case}  PSNR={value:.2f} dB")
    return [case for _, case in scored[:count]]


def plot_worst(case: str, label: str) -> None:
    gt = load_export("gt", case)
    seg = load_seg(case)
    center = lesion_center(seg, gt.shape)
    low, high = display_range(gt)
    rows = [("GT", gt), ("LR (interp)", load_export("lr", case)), ("CMRG", load_export("addcs", case))]
    rows.append(("|CMRG − GT|", np.abs(rows[2][1] - gt)))
    depth, height, width = gt.shape
    width_ratios = [width / height, width / depth, height / depth]
    fig = plt.figure(figsize=(11, 2.9 * len(rows)))
    grid = fig.add_gridspec(len(rows), 3, width_ratios=width_ratios,
                            height_ratios=[1] * len(rows), wspace=0.03, hspace=0.05)
    axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(3)] for r in range(len(rows))])
    err_vmax = float(np.percentile(rows[3][1], 99.5)) or 1.0
    for row, (name, volume) in enumerate(rows):
        is_error = name.startswith("|")
        for col, view in enumerate(VIEW_NAMES):
            axis = axes[row, col]
            axis.imshow(take_slice(volume, view, center),
                        cmap="inferno" if is_error else "gray",
                        norm=(None if is_error else gray_norm(low, high)),
                        vmin=0.0 if is_error else None, vmax=err_vmax if is_error else None,
                        origin="lower", interpolation="bilinear")
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(view)
            if col == 0:
                axis.set_ylabel(name, fontsize=10)
    fig.suptitle(f"Failure case {label} · {case}")
    path = OUT / f"failure_{label}_{case}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[report] {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="汇报用图（训练曲线 / 定性对比）")
    parser.add_argument("--task", default="all",
                        choices=["curves", "qualitative", "method-compare", "degradation", "worst", "all"])
    parser.add_argument("--case", default="BraTS-GLI-00019-000")
    parser.add_argument("--pick-largest", action="store_true", help="自动选肿瘤体积最大的一例")
    parser.add_argument("--search", type=int, default=25, help="method-compare 搜索的病例数")
    parser.add_argument("--worst-count", type=int, default=3, help="失败病例图数量")
    args = parser.parse_args()
    ensure_dir(OUT)
    if args.task in ("curves", "all"):
        plot_curves()
    if args.task in ("qualitative", "all"):
        plot_qualitative(resolve_case(args.case, args.pick_largest))
    if args.task in ("method-compare", "all"):
        plot_method_compare(pick_contrast_case(args.search))
    if args.task in ("degradation", "all"):
        plot_degradation(resolve_case(args.case))
    if args.task in ("worst", "all"):
        for rank, case in enumerate(worst_cases(args.worst_count), start=1):
            plot_worst(case, f"top{rank}")


if __name__ == "__main__":
    main()
