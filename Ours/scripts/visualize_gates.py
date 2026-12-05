"""门控与重建可视化：为 CMRG 各变体生成论文用图。

对指定 checkpoint 在若干验证/测试例上做一次前向，输出：

  recon_views.png                 LR / 重建 / GT / |误差| 三方向切片
  gate_spatial_scale{k}.png       空间门控叠加在重建图上（仅 addcs 有真实空间门控）
  channel_gate.png                各尺度通道门控条形图（addc / addcs）
  gate_stats.csv                  各尺度门控统计（通道 / 空间）
  comparison.png                  多变体并排对比（行=变体，列=三方向）

门控图使用**按分位数自适应**的色标（0 ~ 正值的 p99），而不是固定 0~1，
否则 CMCS 的门控均值只有 1e-3 量级，图会接近全黑。

用法：
    # 单个变体（run-root 下应有 <variant>/ 子目录）
    python scripts/visualize_gates.py --variants addcs \
        --run-root outputs/runs/cmrg_addcs_50ep --split val --cases 3

    # 多个变体并排对比（每个变体单独指定 run 目录）
    python scripts/visualize_gates.py --variants addcs addc concat \
        --variant-run addcs=outputs/runs/abl811_addcs_20ep \
        --variant-run addc=outputs/runs/abl811_addc_20ep \
        --variant-run concat=outputs/runs/abl811_concat_20ep \
        --split val --cases 2 --out-root outputs/figures/gates

    # 整脑、自动挑最好的一例、显示做平滑（论文单图）
    python scripts/visualize_gates.py --variants addcs \
        --run-root outputs/runs/cmrg_addcs_50ep --split val --cases 5 \
        --mode full --best-only --smooth 1.0 --out-root outputs/figures/gates_full

说明：--mode full 对整卷（155×240×240）直接前向，门控图即整脑；
--smooth 只对**显示用**的门控体做高斯平滑，不改变保存的数值统计。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.brats_dataset import BraTSDataset  # noqa: E402
from src.data.collate import CaseBatchCollator  # noqa: E402
from src.models.cmrg import build_model  # noqa: E402
from src.utils.checkpoint import load_checkpoint  # noqa: E402
from src.utils.config import apply_overrides, load_config  # noqa: E402
from src.utils.io import ensure_dir  # noqa: E402

CONFIG_PATH = PROJECT_ROOT / "configs" / "phase2_mask_preservation_v3.yaml"
GROUP_OVERRIDES = {
    "addcs": ["model.fusion_type=addcs", "model.use_reference=True"],
    "addc": ["model.fusion_type=addc", "model.use_reference=True"],
    "concat": ["model.fusion_type=concat", "model.use_reference=True"],
    "target_only": ["model.fusion_type=target_only", "model.use_reference=False"],
}
DATASET_PRESETS = {
    "full": (
        "data/metadata/brats_adult_full_metadata.csv",
        "experiments/splits/BRATS_GLI_1251_1001_125_125_patientgrouped.csv",
    ),
}
VIEW_NAMES = ("axial", "coronal", "sagittal")
CHECKPOINT_ORDER = ("best_fullval_ssim.ckpt", "best_val.ckpt", "latest.ckpt", "last.ckpt")


# --------------------------------------------------------------------------- io
def to_device(value, device: torch.device):
    """把 batch 里的张量与张量字典搬到设备上。"""

    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [to_device(item, device) for item in value]
    return value


def find_checkpoint(root: Path, variant: str, name: str | None) -> Path:
    """在 run 目录里定位 checkpoint（兼容 <root>/<variant>/... 与 <root>/... 两种结构）。"""

    candidates: list[Path] = []
    for base in (root / variant, root):
        if base.is_dir():
            candidates.extend(sorted(base.glob("**/*.ckpt")))
    if not candidates:
        raise FileNotFoundError(f"{root} 下找不到任何 .ckpt（variant={variant}）")
    if name:
        matched = [path for path in candidates if path.name == name]
        if matched:
            return matched[-1]
    for preferred in CHECKPOINT_ORDER:
        matched = [path for path in candidates if path.name == preferred]
        if matched:
            return matched[-1]
    return candidates[-1]


# ----------------------------------------------------------------------- 前向
def crop_batch(batch: dict, starts: tuple[int, int, int], size: tuple[int, int, int]) -> dict:
    """把 batch 里所有与体数据同形状的张量裁到同一 patch。"""

    volume_shape = tuple(int(dim) for dim in batch["target_hr"].shape[-3:])
    slices = tuple(slice(start, start + length) for start, length in zip(starts, size))

    def _crop(value):
        if isinstance(value, torch.Tensor):
            if tuple(value.shape[-3:]) == volume_shape and value.ndim >= 4:
                return value[(...,) + slices]
            return value
        if isinstance(value, dict):
            return {key: _crop(item) for key, item in value.items()}
        return value

    cropped = {key: _crop(value) for key, value in batch.items()}
    cropped["_patch_start"] = starts
    cropped["_patch_size"] = size
    return cropped


def lesion_centered_crop(batch: dict, patch_size: tuple[int, int, int]) -> dict:
    """以肿瘤质心为中心裁一个固定 patch；无标签时退回体数据中心。"""

    volume_shape = tuple(int(dim) for dim in batch["target_hr"].shape[-3:])
    size = tuple(min(int(length), dim) for length, dim in zip(patch_size, volume_shape))
    seg = batch.get("seg_mask")
    center = [dim // 2 for dim in volume_shape]
    if isinstance(seg, torch.Tensor):
        mask = (seg[0] > 0).nonzero()
        if mask.numel() > 0:
            centroid = mask.float().mean(dim=0).round().long().tolist()
            center = [int(value) for value in centroid]
    starts = []
    for centre, length, dim in zip(center, size, volume_shape):
        start = min(max(centre - length // 2, 0), dim - length)
        starts.append(int(start))
    return crop_batch(batch, tuple(starts), size)


def run_variant(
    variant: str,
    checkpoint: Path,
    batch: dict,
    config: dict,
    device: torch.device,
) -> dict:
    """加载一个变体的权重并前向一次，返回 numpy 形式的可视化所需张量。"""

    model = build_model(config).to(device)
    payload = load_checkpoint(str(checkpoint), map_location=device)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[{variant}] state_dict 部分匹配：missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model.eval()

    inputs = {
        "target_lr_interp": batch["target_lr_interp"],
        "reference_hr": batch["reference_hr"],
        "reference_edge": batch["reference_edge"],
        "metadata_vector": batch["metadata_vector"],
        "aux_reference_hr": batch.get("aux_reference_hr"),
        "valid_mask": batch.get("valid_mask"),
    }
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.float16,
                                            enabled=device.type == "cuda"):
        outputs = model(**inputs)

    def _numpy(value):
        return value.detach().float().cpu().numpy()[0, 0]

    gates: dict[str, dict[str, np.ndarray]] = {}
    for scale_name, gate in outputs["gate_maps"].items():
        channel = gate["channel_gate"].detach().float().cpu().numpy()[0, :, 0, 0, 0]
        spatial = gate["spatial_gate"].detach().float().cpu().numpy()[0, 0]
        gates[scale_name] = {"channel": channel, "spatial": spatial}

    return {
        "lr": _numpy(batch["target_lr_interp"]),
        "recon": _numpy(outputs["recon_hr"]),
        "target": _numpy(batch["target_hr"]),
        "residual": _numpy(outputs["residual"]),
        "gates": gates,
    }


# ----------------------------------------------------------------------- 绘图
def _slice(volume: np.ndarray, view: str, center: tuple[int, int, int]) -> np.ndarray:
    depth, height, width = volume.shape
    z, y, x = center
    z = min(max(z, 0), depth - 1)
    y = min(max(y, 0), height - 1)
    x = min(max(x, 0), width - 1)
    if view == "axial":
        return volume[z]
    if view == "coronal":
        return volume[:, y, :]
    return volume[:, :, x]


def _display_range(volume: np.ndarray) -> tuple[float, float]:
    finite = volume[np.isfinite(volume)]
    if finite.size == 0:
        return 0.0, 1.0
    low = float(np.percentile(finite, 1.0))
    high = float(np.percentile(finite, 99.5))
    if high <= low:
        high = low + 1.0
    return low, high


def _gate_range(gate: np.ndarray) -> tuple[float, float] | None:
    """门控显示范围：0 ~ 正值的 p99；全零或近似常数时返回 None（表示无空间信息）。"""

    positive = gate[gate > 1e-9]
    if positive.size == 0:
        return None
    if float(np.std(gate)) < 1e-6:
        return None
    return 0.0, max(float(np.percentile(positive, 99.0)), 1e-6)


def _upsample_to(gate: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    if tuple(gate.shape) == tuple(shape):
        return gate
    tensor = torch.from_numpy(gate).unsqueeze(0).unsqueeze(0).float()
    resized = F.interpolate(tensor, size=shape, mode="trilinear", align_corners=False)
    return resized[0, 0].numpy()


def smooth_for_display(gate: np.ndarray, sigma: float) -> np.ndarray:
    """仅用于显示的高斯平滑（sigma<=0 时原样返回）。"""

    if sigma <= 0:
        return gate
    return gaussian_filter(gate.astype(np.float32), sigma=float(sigma), mode="nearest")


def psnr_against_gt(recon: np.ndarray, target: np.ndarray) -> float:
    """按标准口径（GT 脑掩膜、p0.5/p99.5 归一到 [0,1]、MAX=1）计算 PSNR，用于挑图。"""

    brain = target > 0
    if not brain.any():
        return float("-inf")
    low, high = np.percentile(target[brain], [0.5, 99.5])
    span = max(float(high - low), 1e-6)
    pred = np.where(brain, (recon - low) / span, 0.0)
    truth = np.where(brain, (target - low) / span, 0.0)
    error = float(np.mean((pred[brain] - truth[brain]) ** 2))
    return float("inf") if error <= 0 else float(10.0 * np.log10(1.0 / error))


def save_recon_views(result: dict, path: Path, center: tuple[int, int, int], title: str) -> None:
    rows = (("LR input", result["lr"]), ("Recon", result["recon"]),
            ("GT", result["target"]), ("|Error|", np.abs(result["recon"] - result["target"])))
    low, high = _display_range(result["target"])
    depth, height, width = result["target"].shape
    width_ratios = [width / height, width / depth, height / depth]
    fig = plt.figure(figsize=(11, 13))
    grid = fig.add_gridspec(len(rows), 3, width_ratios=width_ratios, height_ratios=[1] * len(rows),
                            wspace=0.03, hspace=0.04)
    axes = np.array([[fig.add_subplot(grid[row, col]) for col in range(3)] for row in range(len(rows))])
    for row_index, (label, volume) in enumerate(rows):
        error_map = np.abs(result["recon"] - result["target"])
        vmin, vmax = (0.0, _display_range(error_map)[1]) if label == "|Error|" else (low, high)
        cmap = "inferno" if label == "|Error|" else "gray"
        for col_index, view in enumerate(VIEW_NAMES):
            axis = axes[row_index, col_index]
            axis.imshow(_slice(volume, view, center), cmap=cmap, vmin=vmin, vmax=vmax,
                        origin="lower", interpolation="bilinear")
            axis.set_xticks([])
            axis.set_yticks([])
            if row_index == 0:
                axis.set_title(view)
            if col_index == 0:
                axis.set_ylabel(label, fontsize=11)
    fig.suptitle(title)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_spatial_gate(scale_name: str, gate: np.ndarray, recon: np.ndarray, path: Path,
                      center: tuple[int, int, int], title: str, smooth: float = 0.0,
                      underlay: bool = True) -> None:
    """underlay=True：上排叠加、下排门控本身；underlay=False：只画门控（无灰度底图）。"""

    gate_full = _upsample_to(gate, recon.shape)
    gate_range = _gate_range(gate_full)
    if gate_range is None:
        return
    display = smooth_for_display(gate_full, smooth)
    threshold = 0.15 * gate_range[1]
    displayed = np.where(display >= threshold, display, np.nan)
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(alpha=0.0)

    low, high = _display_range(recon)
    depth, height, width = recon.shape
    width_ratios = [width / height, width / depth, height / depth]
    rows = 2 if underlay else 1
    fig = plt.figure(figsize=(12.5, 3.4 * rows + (3.2 if underlay else 0.6)))
    grid = fig.add_gridspec(rows, 3, width_ratios=width_ratios, height_ratios=[1] * rows,
                            wspace=0.03, hspace=0.04)
    axes = np.array([[fig.add_subplot(grid[row, col]) for col in range(3)] for row in range(rows)])
    if rows == 1:
        axes = axes.reshape(1, 3)
    image = None
    for col, view in enumerate(VIEW_NAMES):
        if underlay:
            axes[0, col].imshow(_slice(recon, view, center), cmap="gray", vmin=low, vmax=high,
                                origin="lower", interpolation="bilinear")
            image = axes[0, col].imshow(_slice(displayed, view, center), cmap=cmap,
                                        vmin=gate_range[0], vmax=gate_range[1], origin="lower",
                                        interpolation="bilinear", alpha=0.62)
        else:
            image = axes[0, col].imshow(_slice(display, view, center), cmap="magma",
                                        vmin=gate_range[0], vmax=gate_range[1], origin="lower",
                                        interpolation="bilinear")
        axes[0, col].set_title(view, fontsize=11)
        if underlay:
            axes[1, col].imshow(_slice(display, view, center), cmap="magma",
                                vmin=gate_range[0], vmax=gate_range[1], origin="lower",
                                interpolation="bilinear")
        for row in range(rows):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    if underlay:
        axes[0, 0].set_ylabel("overlay", fontsize=11)
        axes[1, 0].set_ylabel("gate", fontsize=11)
    else:
        axes[0, 0].set_ylabel("gate", fontsize=11)
    fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.02, pad=0.01, label=f"{scale_name} gate")
    fig.suptitle(f"{title} · {scale_name} spatial gate (0–p99)")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_scale_grid(scales: dict[str, np.ndarray], recon: np.ndarray, path: Path,
                    center: tuple[int, int, int], title: str, smooth: float = 0.0,
                    underlay: bool = True) -> None:
    """把一个变体的所有尺度门控画在同一张图：行=尺度，列=三方向。"""

    names = sorted(scales, key=lambda name: int(name.replace("scale", "")))
    if len(names) < 2:
        return
    low, high = _display_range(recon)
    depth, height, width = recon.shape
    width_ratios = [width / height, width / depth, height / depth]
    fig = plt.figure(figsize=(12.5, 3.3 * len(names)))
    grid = fig.add_gridspec(len(names), 3, width_ratios=width_ratios,
                            height_ratios=[1] * len(names), wspace=0.03, hspace=0.05)
    axes = np.array([[fig.add_subplot(grid[row, col]) for col in range(3)] for row in range(len(names))])
    for row, scale_name in enumerate(names):
        gate_full = _upsample_to(scales[scale_name], recon.shape)
        gate_range = _gate_range(gate_full)
        if gate_range is None:
            continue
        display = smooth_for_display(gate_full, smooth)
        shown = np.where(display >= 0.15 * gate_range[1], display, np.nan)
        cmap = plt.get_cmap("magma").copy()
        cmap.set_bad(alpha=0.0)
        for col, view in enumerate(VIEW_NAMES):
            axis = axes[row, col]
            if underlay:
                axis.imshow(_slice(recon, view, center), cmap="gray", vmin=low, vmax=high,
                            origin="lower", interpolation="bilinear")
                axis.imshow(_slice(shown, view, center), cmap=cmap, vmin=gate_range[0],
                            vmax=gate_range[1], origin="lower", interpolation="bilinear", alpha=0.62)
            else:
                axis.imshow(_slice(display, view, center), cmap="magma", vmin=gate_range[0],
                            vmax=gate_range[1], origin="lower", interpolation="bilinear")
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(view)
            if col == 0:
                axis.set_ylabel(scale_name, fontsize=11)
    fig.suptitle(f"{title} · multi-scale spatial gates")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_channel_gate(gates: dict[str, dict[str, np.ndarray]], path: Path, title: str) -> None:
    scale_names = sorted(gates, key=lambda name: int(name.replace("scale", "")))
    fig, axes = plt.subplots(1, len(scale_names), figsize=(4.2 * len(scale_names), 3.2), squeeze=False)
    for axis, scale_name in zip(axes[0], scale_names):
        values = gates[scale_name]["channel"]
        axis.bar(np.arange(values.size), values, color="#3b6ea5", width=0.9)
        axis.axhline(1.0, color="#d62728", linestyle="--", linewidth=1.0, label="init = 1.0")
        axis.set_title(f"{scale_name}: C={values.size}, mean={values.mean():.3f}")
        axis.set_xlabel("channel")
        axis.set_ylabel("gate value")
        axis.set_ylim(0.0, max(1.2, float(values.max()) * 1.1))
        axis.legend(fontsize=7, loc="upper right")
    fig.suptitle(f"{title} · channel gate")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_comparison(results: dict[str, dict], path: Path, center: tuple[int, int, int],
                    patch_shape: tuple[int, int, int], title: str, smooth: float = 0.0,
                    underlay: bool = True) -> None:
    """行=变体，列=三方向；有空间门控的叠加门控，否则显示重建。"""

    variants = list(results)
    first_shape = results[variants[0]]["recon"].shape
    depth, height, width = first_shape
    width_ratios = [width / height, width / depth, height / depth]
    fig = plt.figure(figsize=(11.5, 3.4 * len(variants)))
    grid = fig.add_gridspec(len(variants), 3, width_ratios=width_ratios,
                            height_ratios=[1] * len(variants), wspace=0.03, hspace=0.05)
    axes = np.array([[fig.add_subplot(grid[row, col]) for col in range(3)] for row in range(len(variants))])
    for row, variant in enumerate(variants):
        result = results[variant]
        gate = result["gates"].get("scale1", {}).get("spatial")
        gate_full = _upsample_to(gate, patch_shape) if gate is not None else None
        gate_range = _gate_range(gate_full) if gate_full is not None else None
        displayed = None
        if gate_range is not None:
            smoothed = smooth_for_display(gate_full, smooth)
            displayed = np.where(smoothed >= 0.15 * gate_range[1], smoothed, np.nan)
            cmap = plt.get_cmap("magma").copy()
            cmap.set_bad(alpha=0.0)
        low, high = _display_range(result["recon"])
        for col, view in enumerate(VIEW_NAMES):
            axis = axes[row, col]
            if underlay or displayed is None:
                axis.imshow(_slice(result["recon"], view, center), cmap="gray", vmin=low, vmax=high,
                            origin="lower", interpolation="bilinear")
            if displayed is not None:
                image = _slice(displayed, view, center)
                if underlay:
                    axis.imshow(image, cmap=cmap, vmin=gate_range[0], vmax=gate_range[1],
                                origin="lower", interpolation="bilinear", alpha=0.62)
                else:
                    axis.imshow(_slice(smooth_for_display(gate_full, smooth), view, center),
                                cmap="magma", vmin=gate_range[0], vmax=gate_range[1],
                                origin="lower", interpolation="bilinear")
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(view)
            if col == 0:
                suffix = "" if gate_range is not None else " (no spatial gate)"
                axis.set_ylabel(f"{variant}{suffix}", fontsize=11)
    fig.suptitle(f"{title} · scale1 gate overlay")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_stats(rows: list[dict], path: Path) -> None:
    fields = ["variant", "case_id", "scale", "channels", "channel_min", "channel_max", "channel_mean",
              "spatial_mean", "spatial_p50", "spatial_p98", "spatial_std", "spatial_nonzero_ratio"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description="CMRG 门控 / 重建可视化")
    parser.add_argument("--variants", nargs="+", default=["addcs"], choices=sorted(GROUP_OVERRIDES))
    parser.add_argument("--run-root", default=None, help="包含 <variant>/ 的 run 根目录")
    parser.add_argument("--variant-run", nargs="*", default=[],
                        help="按变体指定 run 目录，格式 addcs=outputs/runs/xxx")
    parser.add_argument("--checkpoint", default="best_fullval_ssim.ckpt")
    parser.add_argument("--split", default="val", choices=["val", "test", "train"])
    parser.add_argument("--dataset", default="full", choices=sorted(DATASET_PRESETS))
    parser.add_argument("--cases", type=int, default=3, help="可视化例数（从 split 开头取）")
    parser.add_argument("--mode", default="patch", choices=["patch", "full"],
                        help="patch=肿瘤中心固定块（快）；full=整卷前向（整脑图）")
    parser.add_argument("--patch-size", type=int, nargs=3, default=None,
                        help="patch 模式的裁剪尺寸，默认取 config 的 data.patch_size")
    parser.add_argument("--best-only", action="store_true",
                        help="先按 PSNR 评估前 --cases 例，只画最好的一例")
    parser.add_argument("--smooth", type=float, default=0.0,
                        help="门控显示用高斯平滑 sigma（体素），仅影响出图，不改统计")
    parser.add_argument("--no-underlay", action="store_true",
                        help="门控图不叠加灰度底图，只显示门控本身")
    parser.add_argument("--out-root", default="outputs/figures/gates")
    args = parser.parse_args()

    variant_roots: dict[str, Path] = {}
    for item in args.variant_run:
        name, _, path = item.partition("=")
        if not path:
            parser.error(f"--variant-run 需要 name=path 形式，收到 {item!r}")
        variant_roots[name] = Path(path)

    metadata_rel, split_rel = DATASET_PRESETS[args.dataset]
    base_config = apply_overrides(load_config(CONFIG_PATH), GROUP_OVERRIDES[args.variants[0]])
    base_config["data"]["metadata_csv"] = str(PROJECT_ROOT / metadata_rel)
    base_config["data"]["split_file"] = str(PROJECT_ROOT / split_rel)

    dataset = BraTSDataset(base_config, split=args.split, training=False)
    collator = CaseBatchCollator()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = ensure_dir(PROJECT_ROOT / args.out_root)
    stats_rows: list[dict] = []
    case_count = min(args.cases, len(dataset.records))

    def prepare(index: int) -> tuple[str, dict, tuple[int, int, int], tuple[int, int, int]]:
        """取第 index 例并按其模式准备前向输入。"""

        case_id = str(dataset.records[index]["case_id"])
        batch = collator([dataset[index]])
        batch = {key: to_device(value, device) for key, value in batch.items()}
        if args.mode == "full":
            shape = tuple(int(dim) for dim in batch["target_hr"].shape[-3:])
            return case_id, batch, shape, tuple(length // 2 for length in shape)
        cropped = lesion_centered_crop(batch, tuple(args.patch_size or base_config["data"]["patch_size"]))
        shape = tuple(int(dim) for dim in cropped["target_hr"].shape[-3:])
        return case_id, cropped, shape, tuple(length // 2 for length in shape)

    def checkpoint_for(variant: str) -> Path:
        run_root = variant_roots.get(variant) or (
            PROJECT_ROOT / args.run_root if args.run_root else None
        )
        if run_root is None:
            parser.error(f"变体 {variant} 未指定 run 目录（--run-root 或 --variant-run）")
        return find_checkpoint(run_root, variant, args.checkpoint)

    case_indices = list(range(case_count))
    if args.best_only and case_indices:
        scorer = args.variants[0]
        scorer_ckpt = checkpoint_for(scorer)
        scorer_config = apply_overrides(load_config(CONFIG_PATH), GROUP_OVERRIDES[scorer])
        scores: list[tuple[float, int]] = []
        for index in case_indices:
            case_id, prepared, _, _ = prepare(index)
            result = run_variant(scorer, scorer_ckpt, prepared, scorer_config, device)
            score = psnr_against_gt(result["recon"], result["target"])
            scores.append((score, index))
            print(f"[gates] select {case_id} {scorer} psnr={score:.2f} dB", flush=True)
        best_score, best_index = max(scores, key=lambda item: item[0])
        case_indices = [best_index]
        print(f"[gates] best case = {dataset.records[best_index]['case_id']} ({best_score:.2f} dB)", flush=True)

    print(f"[gates] variants={args.variants} split={args.split} mode={args.mode} "
          f"cases={len(case_indices)} device={device.type}", flush=True)

    for index in case_indices:
        case_id, prepared, shape, center = prepare(index)

        results: dict[str, dict] = {}
        for variant in args.variants:
            checkpoint = checkpoint_for(variant)
            config = apply_overrides(load_config(CONFIG_PATH), GROUP_OVERRIDES[variant])
            result = run_variant(variant, checkpoint, prepared, config, device)
            results[variant] = result
            print(f"[gates] {case_id} {variant} <- {checkpoint}", flush=True)

            variant_dir = ensure_dir(out_root / variant / case_id)
            save_recon_views(result, variant_dir / "recon_views.png", center, f"{variant} · {case_id}")

            has_spatial = False
            spatial_scales: dict[str, np.ndarray] = {}
            for scale_name, gate in result["gates"].items():
                spatial = gate["spatial"]
                gate_range = _gate_range(spatial)
                if gate_range is not None:
                    has_spatial = True
                    spatial_scales[scale_name] = spatial
                    save_spatial_gate(scale_name, spatial, result["recon"],
                                      variant_dir / f"gate_spatial_{scale_name}.png", center,
                                      f"{variant} · {case_id}", smooth=args.smooth,
                                      underlay=not args.no_underlay)
                stats_rows.append({
                    "variant": variant,
                    "case_id": case_id,
                    "scale": scale_name,
                    "channels": int(gate["channel"].size),
                    "channel_min": float(gate["channel"].min()),
                    "channel_max": float(gate["channel"].max()),
                    "channel_mean": float(gate["channel"].mean()),
                    "spatial_mean": float(spatial.mean()),
                    "spatial_p50": float(np.percentile(spatial, 50)),
                    "spatial_p98": float(np.percentile(spatial, 98)),
                    "spatial_std": float(spatial.std()),
                    "spatial_nonzero_ratio": float(np.mean(spatial > 1e-9)),
                })
            save_channel_gate(result["gates"], variant_dir / "channel_gate.png", f"{variant} · {case_id}")
            if spatial_scales:
                save_scale_grid(spatial_scales, result["recon"], variant_dir / "gate_scales.png",
                                center, f"{variant} · {case_id}", smooth=args.smooth,
                                underlay=not args.no_underlay)
            if not has_spatial:
                print(f"[gates] {case_id} {variant} 无真实空间门控，仅输出重建图与通道门控图", flush=True)

        if len(results) > 1:
            save_comparison(results, out_root / f"comparison_{case_id}.png", center, shape,
                            f"CMRG variant comparison · {case_id}", smooth=args.smooth,
                            underlay=not args.no_underlay)

    write_stats(stats_rows, out_root / "gate_stats.csv")
    print(f"[gates] done -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
