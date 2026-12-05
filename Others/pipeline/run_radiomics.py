"""放射组学可重复性（ICC / CCC），脚本位于 Down/Radiomics。

    python pipeline/run_radiomics.py [--variants gt lr concat addc addcs] [--force]

两步：extract（提取特征，可断点续跑）→ analyze（ICC 统计）。
需要 config.RAD_PYTHON 指向 pyradiomics 环境。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common import ensure_dirs, run
from config import DOWN_RAD_CWD, EVAL, RAD_ROOT, RADIOMICS, RAD_PYTHON

SCRIPT = str(RADIOMICS["script"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=RADIOMICS["variants"])
    parser.add_argument("--split", default=EVAL["split"])
    parser.add_argument("--workers", type=int, default=RADIOMICS["workers"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    ensure_dirs()

    parts = Path(RADIOMICS["parts_dir"])
    merged = Path(RAD_ROOT) / f"radiomics_features_{args.split}.csv"

    run(
        [
            RAD_PYTHON, SCRIPT, "extract",
            "--variants", *args.variants,
            "--split", args.split,
            "--workers", str(args.workers),
            "--parts-dir", str(parts),
            "--merge-out", str(merged),
        ],
        step=f"radiomics:extract:{args.split}",
        cwd=DOWN_RAD_CWD,
        force=args.force,
        log_name="radiomics_extract",
    )

    run(
        [RAD_PYTHON, SCRIPT, "analyze", "--features", str(merged)],
        step=f"radiomics:analyze:{args.split}",
        cwd=DOWN_RAD_CWD,
        force=args.force,
        log_name="radiomics_analyze",
    )

    print(f"\n[radiomics done] 汇总见 {RAD_ROOT / 'radiomics_summary_test127.csv'}", flush=True)


if __name__ == "__main__":
    main()
