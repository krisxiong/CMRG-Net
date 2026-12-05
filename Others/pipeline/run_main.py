"""主实验：CMRG（CMCS）训练 → test 导出 → 四套指标。

    python pipeline/run_main.py [--epochs 20] [--force]

产物：
    Ours/outputs/runs/cmrg_addcs_{epochs}ep/...           checkpoint 与日志
    Ours/outputs/inference/brats1251_exports/addcs/       125 例 test SR 卷
    Others/runs/metrics/test/addcs__{std,fid,extra,lpips}.csv
"""

from __future__ import annotations

import argparse

from common import ensure_dirs, run
from config import TRAIN, VARIANTS, WORK1
from steps import evaluate, export_work1, train_work1

OURS = VARIANTS["ours"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=TRAIN["epochs"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    ensure_dirs()

    run_root = WORK1 / "outputs" / "runs" / f"cmrg_{OURS}_{args.epochs}ep"

    run(*train_work1(OURS, args.epochs, run_root)[:2], force=args.force,
        log_name=f"main_train_{OURS}")
    run(*export_work1(OURS, run_root)[:2], force=args.force, log_name=f"main_export_{OURS}")
    for _step, command, cwd in evaluate(OURS):
        run(command, step=_step, cwd=cwd, force=args.force)

    print(f"\n[main done] 主实验完成：{OURS}", flush=True)


if __name__ == "__main__":
    main()
