"""全部对比实验：6 个外部 SR 基线，一条命令跑完。

    python pipeline/run_compare.py [--epochs 20] [--parallel 2] [--force]

每个基线内部串行：训练 → test 导出 → 四套指标；
不同基线之间按 --parallel 并发（默认取 config.PARALLEL）。
"""

from __future__ import annotations

import argparse

from common import ensure_dirs, run, run_parallel
from config import PARALLEL, TRAIN, VARIANTS
from steps import evaluate, export_external, train_external


def chain(method: str, epochs: int, force: bool) -> None:
    run(*train_external(method, epochs)[:2], force=force, log_name=f"cmp_train_{method}")
    run(*export_external(method)[:2], force=force, log_name=f"cmp_export_{method}")
    for step, command, cwd in evaluate(method):
        run(command, step=step, cwd=cwd, force=force)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=TRAIN["epochs"])
    parser.add_argument("--parallel", type=int, default=PARALLEL)
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    methods = args.methods or VARIANTS["compare"]
    ensure_dirs()
    print(f"[compare] methods={methods} parallel={args.parallel}", flush=True)

    # 先训练（可用并发），再导出与评估（同样按方法并发）
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        futures = [pool.submit(chain, method, args.epochs, args.force) for method in methods]
        for future in futures:
            future.result()

    print(f"\n[compare done] {len(methods)} 个基线完成", flush=True)


if __name__ == "__main__":
    main()
