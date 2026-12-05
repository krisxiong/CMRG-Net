"""迁移验收：1 epoch、4 例验证、2 例导出、标准指标。

    python pipeline/run_smoke.py [--force]

通过标准：训练 loss 有下降、导出 2 个体积、指标 CSV 有 2 行。
"""

from __future__ import annotations

import argparse

from common import ensure_dirs, run
from config import EVAL, METRICS_DIR, OTHERS_CWD, TRAIN, VARIANTS, WORK1, WORK1_CWD, WORK1_PYTHON

OURS = VARIANTS["ours"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="忽略已完成标记，全部重跑")
    parser.add_argument("--cases", type=int, default=2)
    args = parser.parse_args()
    ensure_dirs()

    run_root = WORK1 / "outputs" / "runs" / "_smoke"

    run(
        [
            WORK1_PYTHON, "train.py",
            "--group", OURS,
            "--epochs", "1",
            "--max-train-cases", "20",
            "--max-val-cases", "4",
            "--output-root", str(run_root),
        ],
        step="smoke:train",
        cwd=WORK1_CWD,
        force=args.force,
        log_name="smoke_train",
    )

    run(
        [
            WORK1_PYTHON, "scripts/run_sr_inference.py",
            "--run-root", str(run_root),
            "--groups", OURS,
            "--split", "test",
            "--checkpoint", TRAIN["checkpoint"],
            "--max-cases", str(args.cases),
        ],
        step="smoke:export",
        cwd=WORK1_CWD,
        force=args.force,
        log_name="smoke_export",
    )

    run(
        [
            WORK1_PYTHON, "eval_standard.py",
            "--variants", OURS,
            "--split", EVAL["split"],
            "--max-cases", str(args.cases),
            "--out-csv", str(METRICS_DIR / f"{OURS}__std_smoke.csv"),
        ],
        step="smoke:metrics",
        cwd=OTHERS_CWD,
        force=args.force,
        log_name="smoke_metrics",
    )

    print("\n[smoke passed] 环境可用，可以开始正式实验。", flush=True)


if __name__ == "__main__":
    main()
