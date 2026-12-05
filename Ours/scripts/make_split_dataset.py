"""生成 MEN / MET / PED 的患者级划分（只读目录名，不读影像内容）。

    python scripts/make_split_dataset.py --dataset men --root E:/BraTS_MEN/train
    python scripts/make_split_dataset.py --dataset met --root E:/BraTS_MET/train
    python scripts/make_split_dataset.py --dataset ped --root "E:/BraTS2023-PET/ASNR-MICCAI-BraTS2023-PED-Challenge-TrainingData/ASNR-MICCAI-BraTS2023-PED-Challenge-TrainingData"

规则
----
* 患者 = case_id 去掉末尾的 "-NNN"（同一个患者的多 session 不会被拆开）；
* MEN / MET：val 与 test 尽量只取单 session 患者，保证"每个评估患者只出现 1 例"，
  病例数精确命中目标；若单 session 患者不足，自动改用贪心组合（会打印提示）；
* PED：五折，按患者整组分配，折间病例数差不超过 1。

输出
----
* `experiments/splits/<名称>.csv`
* `experiments/splits/<名称>_manifest.json`（含计数与 SHA256）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Iterable

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_ROOT / "experiments" / "splits"

PRESETS = {
    "men": {"prefix": "BraTS-MEN", "counts": {"train": 750, "val": 125, "test": 125}},
    "met": {"prefix": "BraTS-MET", "counts": {"train": 105, "val": 30, "test": 30}},
    "ped": {"prefix": "BraTS-PED", "folds": 5},
}


def scan_cases(root: Path, prefix: str) -> list[str]:
    """Recursively collect case directories whose name starts with ``prefix``."""

    cases = []
    for path in root.rglob(f"{prefix}-*"):
        if path.is_dir() and any(path.glob("*seg.nii.gz")):
            cases.append(path.name)
    return sorted(set(cases))


def patient_of(case_id: str) -> str:
    return case_id.rsplit("-", 1)[0]


def group_by_patient(cases: Iterable[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for case in cases:
        groups.setdefault(patient_of(case), []).append(case)
    return {patient: sorted(items) for patient, items in groups.items()}


def pick_patients(
    groups: dict[str, list[str]], target: int, pool: list[str]
) -> list[str]:
    """Greedily pick patients from ``pool`` whose case counts sum exactly to ``target``."""

    chosen: list[str] = []
    remaining = target
    # 先取单 session，再按 session 数从小到大
    for patient in sorted(pool, key=lambda p: (len(groups[p]), p)):
        size = len(groups[patient])
        if size <= remaining:
            chosen.append(patient)
            remaining -= size
        if remaining == 0:
            break
    if remaining != 0:
        raise SystemExit(f"无法凑出精确的 {target} 例（还差 {remaining}），请调整目标或检查数据")
    return chosen


def build_holdout(groups: dict[str, list[str]], counts: dict[str, int], seed: int) -> pd.DataFrame:
    patients = sorted(groups)
    singles = [p for p in patients if len(groups[p]) == 1]
    rng = random.Random(seed)

    val_target, test_target = counts["val"], counts["test"]
    need_singles = val_target + test_target
    if len(singles) >= need_singles:
        pool = singles[:]
        rng.shuffle(pool)
        val_patients = set(pool[:val_target])
        test_patients = set(pool[val_target:need_singles])
        print(f"  val/test 全部来自单 session 患者（{len(singles)} 名可选）")
    else:
        rest = [p for p in patients if p not in singles]
        rng.shuffle(rest)
        val_patients = set(
            pick_patients(groups, val_target, [*singles, *rest])
        )
        remaining_pool = [p for p in [*singles, *rest] if p not in val_patients]
        test_patients = set(pick_patients(groups, test_target, remaining_pool))
        print("  [提示] 单 session 患者不足，val/test 含多 session 患者")

    rows = []
    for patient, items in groups.items():
        split = "val" if patient in val_patients else "test" if patient in test_patients else "train"
        for case in items:
            rows.append({"case_id": case, "patient_group": patient, "split": split})
    return pd.DataFrame(rows).sort_values(["split", "case_id"]).reset_index(drop=True)


def build_folds(groups: dict[str, list[str]], folds: int, seed: int) -> pd.DataFrame:
    patients = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(patients)
    buckets: list[list[str]] = [[] for _ in range(folds)]
    load = [0] * folds
    for patient in sorted(patients, key=lambda p: -len(groups[p])):
        index = load.index(min(load))
        buckets[index].append(patient)
        load[index] += len(groups[patient])

    rows = []
    for fold, bucket in enumerate(buckets):
        for patient in bucket:
            for case in groups[patient]:
                rows.append({"case_id": case, "patient_group": patient, "fold": fold})
    print("  各折病例数：" + ", ".join(str(size) for size in load))
    return pd.DataFrame(rows).sort_values(["fold", "case_id"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(PRESETS))
    parser.add_argument("--root", required=True, help="病例目录所在路径（会递归查找）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-name", default=None)
    args = parser.parse_args()

    preset = PRESETS[args.dataset]
    root = Path(args.root)
    cases = scan_cases(root, preset["prefix"])
    if not cases:
        raise SystemExit(f"在 {root} 下没有找到 {preset['prefix']}-* 病例目录")
    groups = group_by_patient(cases)
    print(f"[{args.dataset}] cases={len(cases)} patients={len(groups)} "
          f"multi_session_patients={sum(1 for v in groups.values() if len(v) > 1)}")

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    if "folds" in preset:
        table = build_folds(groups, preset["folds"], args.seed)
        name = args.out_name or f"{preset['prefix'].replace('-', '_')}_{preset['folds']}fold_patientgrouped"
        counts = {"folds": table["fold"].value_counts().sort_index().to_dict()}
    else:
        table = build_holdout(groups, preset["counts"], args.seed)
        case_counts = table["split"].value_counts().to_dict()
        patient_counts = table.groupby("split")["patient_group"].nunique().to_dict()
        assert case_counts == preset["counts"], f"病例数不符：{case_counts} != {preset['counts']}"
        overlap = table.groupby("patient_group")["split"].nunique().max()
        assert overlap == 1, "存在跨集患者"
        name = args.out_name or (
            f"{preset['prefix'].replace('-', '_')}_{preset['counts']['train']}_"
            f"{preset['counts']['val']}_{preset['counts']['test']}_patientgrouped"
        )
        counts = {"cases": case_counts, "patients": patient_counts}

    out_csv = SPLIT_DIR / f"{name}.csv"
    table.to_csv(out_csv, index=False)
    manifest = {
        "dataset": args.dataset,
        "root": str(root),
        "seed": args.seed,
        "cases": len(cases),
        "patients": len(groups),
        "counts": counts,
        "sha256": hashlib.sha256(out_csv.read_bytes()).hexdigest(),
    }
    manifest_path = SPLIT_DIR / f"{name}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(manifest["counts"], ensure_ascii=False))
    print(f"written -> {out_csv}")
    print(f"manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
