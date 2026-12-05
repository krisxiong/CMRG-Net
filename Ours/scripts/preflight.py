"""Read-only Work1 server preflight. It never starts training."""

from __future__ import annotations

import csv
import importlib.util
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path


def fail(message: str) -> None:
    raise SystemExit(f"PREFLIGHT FAIL: {message}")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        fail(f"missing file: {path}")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    driver = root / "train.py"
    snapshot = root / "configs/phase2_mask_preservation_v3.yaml"
    if not driver.is_file() or not snapshot.is_file():
        fail("training driver or frozen v3 config is missing")

    full = read_csv(root / "data/metadata/brats_adult_full_metadata.csv")
    cases = {row["case_id"] for row in full}
    if len(full) != 5004 or len(cases) != 1251:
        fail(f"full metadata size mismatch: rows={len(full)}, cases={len(cases)}")
    missing: list[str] = []
    paths = {row[key] for row in full for key in ("filepath", "seg_path")}
    if len(paths) != 6255:
        fail(f"expected 6255 unique raw files, got {len(paths)}")
    for relative in paths:
        candidate = root / relative
        if not relative.startswith("data/raw/2023GLI_Train/") or ".." in Path(relative).parts:
            fail(f"unexpected metadata path: {relative}")
        if not candidate.is_file():
            missing.append(relative)
    if missing:
        fail(f"{len(missing)} raw files are missing, first: {missing[0]}")

    split_main = read_csv(root / "experiments/splits/BRATS_GLI_1251_1001_125_125_patientgrouped.csv")
    counts = Counter(row["split"] for row in split_main)
    if {row["case_id"] for row in split_main} != cases or len(split_main) != 1251:
        fail(f"patient-grouped split does not cover the 1251 metadata cases: {counts}")
    if set(counts) != {"train", "val", "test"}:
        fail(f"patient-grouped split has unexpected split names: {counts}")
    by_group: dict[str, set[str]] = defaultdict(set)
    for row in split_main:
        by_group[row["case_id"].rsplit("-", 1)[0]].add(row["split"])
    if any(len(splits) != 1 for splits in by_group.values()):
        fail("patient-prefix groups cross the train/val/test splits")

    split_5fold = read_csv(root / "experiments/splits/BRATS_GLI_1251_5fold_patientgrouped.csv")
    fold_counts = Counter(row["fold"] for row in split_5fold)
    if {row["case_id"] for row in split_5fold} != cases or len(split_5fold) != 1251:
        fail(f"5-fold split does not cover the 1251 metadata cases: {fold_counts}")
    fold_groups: dict[str, set[str]] = defaultdict(set)
    for row in split_5fold:
        fold_groups[row["case_id"].rsplit("-", 1)[0]].add(row["fold"])
    if any(len(folds) != 1 for folds in fold_groups.values()):
        fail("patient-prefix groups cross the 5 folds")

    required = ("torch", "monai", "numpy", "scipy", "pandas", "nibabel", "skimage", "yaml", "matplotlib", "tqdm", "tensorboard")
    absent = [name for name in required if importlib.util.find_spec(name) is None]
    if absent:
        fail("missing Python modules: " + ", ".join(absent))
    try:
        import torch
    except Exception as exc:
        fail(f"PyTorch cannot load: {exc}")
    if not torch.cuda.is_available():
        fail("CUDA GPU is unavailable to this Python environment")
    device = torch.cuda.get_device_properties(0)
    print(f"GPU: {device.name}; VRAM: {device.total_memory / 2**30:.1f} GiB; torch: {torch.__version__}")

    check = subprocess.run(
        [sys.executable, str(driver), "--help"], cwd=root, capture_output=True, text=True
    )
    if check.returncode != 0:
        fail("driver import check failed: " + (check.stderr or check.stdout)[-1200:])
    print(
        "PREFLIGHT PASS: raw data 1251 cases / 6255 files; "
        f"patient-grouped split {counts['train']}/{counts['val']}/{counts['test']}; "
        f"5-fold sizes {dict(sorted(fold_counts.items()))}; imports and CUDA available"
    )


if __name__ == "__main__":
    main()
