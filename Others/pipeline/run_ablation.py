"""全部消融实验：拼接融合 → 仅通道门控 → CMCS（主方法）。

    python pipeline/run_ablation.py [--epochs 20] [--parallel 2] [--force]

三个变体共用同一套训练协议与划分；CMCS 若已被 run_main.py 跑过会自动跳过。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

from common import ensure_dirs, run
from config import PARALLEL, TRAIN, VARIANTS, WORK1
from steps import evaluate, export_work1, train_work1

ABLATION_ROOTS = {
    "concat": "cmrg_concat",
    "addc": "cmrg_addc",
    "addcs": "cmrg_addcs",
}


def chain(variant: str, epochs: int, force: bool) -> None:
    run_root = WORK1 / "outputs" / "runs" / f"{ABLATION_ROOTS[variant]}_{epochs}ep"
    run(*train_work1(variant, epochs, run_root)[:2], force=force, log_name=f"abl_train_{variant}")
    run(*export_work1(variant, run_root)[:2], force=force, log_name=f"abl_export_{variant}")
    for step, command, cwd in evaluate(variant):
        run(command, step=step, cwd=cwd, force=force)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=TRAIN["epochs"])
    parser.add_argument("--parallel", type=int, default=PARALLEL)
    parser.add_argument("--variants", nargs="+", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    variants = args.variants or VARIANTS["ablation"]
    ensure_dirs()
    print(f"[ablation] variants={variants} parallel={args.parallel}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        futures = [pool.submit(chain, variant, args.epochs, args.force) for variant in variants]
        for future in futures:
            future.result()

    print(f"\n[ablation done] {len(variants)} 个变体完成", flush=True)


if __name__ == "__main__":
    main()
