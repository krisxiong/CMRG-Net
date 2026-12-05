"""Export whole-volume SR reconstructions for a 2D baseline checkpoint.

The downstream segmentation protocol (``Down/Segmentation/eval_downstream.py``)
replaces the T2 channel with an exported NIfTI that shares the geometry of the
raw T2 file.  This script builds those volumes for one 2D baseline:

* every case uses the deterministic evaluation degradation of
  ``_shared/protocol.py`` (the same observation the baselines were scored on),
* the coronal plane patch model is applied with a sliding window over the full
  ``D x W`` plane and averaged with uniform weights,
* the result is rewritten into the raw T2 affine / XYZ layout.

Usage:
    python export_sr.py --method minet --split test --max-cases 3
    python export_sr.py --method minet --split test
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from _shared.dataset import load_split  # noqa: E402
from _shared.protocol import EVAL_LEVEL, build_degrader, case_paths, prepare_case, stable_seed  # noqa: E402
from methods.registry import METHODS, build_model  # noqa: E402

DEFAULT_OUT = PROJECT_ROOT.parent / "Ours" / "outputs" / "inference" / "brats1251_exports"


def plane_windows(length: int, patch: int) -> list[int]:
    """Sliding-window start positions covering ``length`` with the given patch."""

    if length <= patch:
        return [0]
    stride = max(1, patch // 2)
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


def reconstruct_volume(
    model: torch.nn.Module,
    lr_volume: np.ndarray,
    ref_volume: np.ndarray,
    patch: int,
    batch: int,
    device: torch.device,
    mode: str = "full",
) -> np.ndarray:
    """Rebuild the DHW volume by running the 2D model over every coronal plane.

    ``mode='full'`` feeds the whole ``D x W`` plane in one forward pass, which is
    valid for the fully convolutional baselines (the output keeps the input
    size).  ``mode='sliding'`` tiles the plane with ``patch`` windows and averages
    the overlaps; it is required by DCAMSR, whose cross-attention projection is
    instantiated for a fixed spatial size.
    """

    depth, _, width = lr_volume.shape

    if mode == "full":
        output = np.zeros_like(lr_volume, dtype=np.float32)
        planes = lr_volume.shape[1]
        for start in range(0, planes, batch):
            stop = min(start + batch, planes)
            lr_chunk = torch.from_numpy(
                np.ascontiguousarray(np.transpose(lr_volume[:, start:stop, :], (1, 0, 2)))[:, None]
            ).float().to(device)
            ref_chunk = torch.from_numpy(
                np.ascontiguousarray(np.transpose(ref_volume[:, start:stop, :], (1, 0, 2)))[:, None]
            ).float().to(device)
            with torch.no_grad():
                prediction = model(lr_chunk, ref_chunk).float().cpu().numpy()
            output[:, start:stop, :] = np.transpose(prediction[:, 0], (1, 0, 2))
        return output

    output = np.zeros_like(lr_volume, dtype=np.float32)
    z_starts, w_starts = plane_windows(depth, patch), plane_windows(width, patch)

    pending_lr: list[np.ndarray] = []
    pending_ref: list[np.ndarray] = []
    pending_meta: list[tuple[int, int, int]] = []

    def flush() -> None:
        if not pending_lr:
            return
        lr_batch = torch.from_numpy(np.stack(pending_lr)).float().to(device)
        ref_batch = torch.from_numpy(np.stack(pending_ref)).float().to(device)
        with torch.no_grad():
            prediction = model(lr_batch, ref_batch).float().cpu().numpy()
        for row, (plane_index, start_d, start_w) in enumerate(pending_meta):
            output[start_d:start_d + patch, plane_index, start_w:start_w + patch] += prediction[row, 0]
        pending_lr.clear()
        pending_ref.clear()
        pending_meta.clear()

    counts = np.zeros_like(output, dtype=np.float32)
    for plane_index in range(lr_volume.shape[1]):
        plane_lr = lr_volume[:, plane_index, :]
        plane_ref = ref_volume[:, plane_index, :]
        for start_d in z_starts:
            for start_w in w_starts:
                pending_lr.append(
                    np.ascontiguousarray(plane_lr[start_d:start_d + patch, start_w:start_w + patch])[None]
                )
                pending_ref.append(
                    np.ascontiguousarray(plane_ref[start_d:start_d + patch, start_w:start_w + patch])[None]
                )
                pending_meta.append((plane_index, start_d, start_w))
                if len(pending_lr) >= batch:
                    flush()
    flush()
    counts = np.zeros((depth, width), dtype=np.float32)
    for start_d in z_starts:
        for start_w in w_starts:
            counts[start_d:start_d + patch, start_w:start_w + patch] += 1.0
    counts = np.maximum(counts, 1.0)[:, None, :]
    return output / counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Export whole-volume SR for one 2D baseline.")
    parser.add_argument("--method", required=True, choices=list(METHODS))
    parser.add_argument("--split", default="test", choices=["val", "test", "train"])
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--run-root", default=str(PROJECT_ROOT / "runs"))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT))
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--mode", default="auto", choices=["auto", "full", "sliding"],
        help="auto = full plane inference, except DCAMSR (fixed attention size) which uses sliding windows.",
    )
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true", help="Skip cases whose export already exists.")
    args = parser.parse_args()

    mode = args.mode
    if mode == "auto":
        mode = "sliding" if args.method == "dcamsr" else "full"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = Path(args.run_root) / args.method / args.checkpoint
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing checkpoint {checkpoint}")
    model = build_model(args.method, patch_size=args.patch_size).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device)["model"])
    model.eval()

    cases = load_split(args.split)
    if args.max_cases:
        cases = cases[: args.max_cases]

    out_dir = Path(args.out_root) / args.method
    out_dir.mkdir(parents=True, exist_ok=True)
    degrader = build_degrader()

    started = time.time()
    for index, case_id in enumerate(cases, start=1):
        output_path = out_dir / f"{case_id}_t2_sr.nii.gz"
        if args.skip_existing and output_path.exists():
            print(f"[{args.method}] {index}/{len(cases)} {case_id} skipped (exists)", flush=True)
            continue
        target_path, _ = case_paths(case_id)
        affine = nib.load(str(target_path)).affine
        seed = stable_seed(case_id, EVAL_LEVEL, "others_eval_v1")
        _, reference, lr, _ = prepare_case(case_id, degrader, EVAL_LEVEL, seed=seed)
        volume = reconstruct_volume(model, lr, reference, args.patch_size, args.batch, device, mode)
        nib.save(
            nib.Nifti1Image(np.transpose(volume, (2, 1, 0)).astype(np.float32), affine),
            str(output_path),
        )
        elapsed = time.time() - started
        print(
            f"[{args.method}] {index}/{len(cases)} {case_id} "
            f"{elapsed/max(index,1):.1f}s/case eta={elapsed/max(index,1)*(len(cases)-index)/60:.1f}min",
            flush=True,
        )


if __name__ == "__main__":
    main()
