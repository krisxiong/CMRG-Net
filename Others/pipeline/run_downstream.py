"""下游分割验证（Down/Segmentation 下的 MONAI SegResNet）。

模式一（默认，推荐）：一个 GT 分割器跑全部变体
    python pipeline/run_downstream.py --mode frozen
    → 分别用 GT T2、GT T1CE+T2 训练一个分割器（若不存在），
      再对 gt/lr/concat/addc/addcs 做零样本推理。

模式二：每个变体各训一个分割器
    python pipeline/run_downstream.py --mode trained --variants gt lr concat addc addcs
    → 每个变体 × 每种输入设置各训 50 epoch，再用自己的模型评估。
"""

from __future__ import annotations

import argparse

from common import ensure_dirs, run
from config import (
    DOWN_SEG_CWD,
    DOWNSTREAM,
    EVAL,
    EXPORTS,
    PARALLEL,
    SEG_EVAL,
    SEG_ROOT,
    WORK1_PYTHON,
)


def train_seg(variant: str, input_mode: str, tag: str, force: bool) -> None:
    command = [
        WORK1_PYTHON, "train_segmentation.py",
        "--input-mode", input_mode,
        "--split", "811",
        "--variant", variant,
        "--epochs", str(DOWNSTREAM["epochs"]),
        "--patch", *[str(v) for v in DOWNSTREAM["patch"]],
        "--roi", *[str(v) for v in DOWNSTREAM["roi"]],
        "--num-workers", str(DOWNSTREAM["workers"]),
        "--output-root", str(SEG_ROOT),
        "--tag", tag,
    ]
    if variant != "gt":
        command += ["--variant-root", str(EXPORTS)]
    run(command, step=f"segtrain:{input_mode}:{variant}", cwd=DOWN_SEG_CWD, force=force,
        log_name=f"segtrain_{input_mode}_{variant}")


def eval_seg(checkpoint_tag: str, input_mode: str, variants: list[str], out_tag: str, force: bool) -> None:
    checkpoint = SEG_ROOT / checkpoint_tag / "checkpoints" / "best.ckpt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"分割器 checkpoint 不存在：{checkpoint}")

    command = [
        WORK1_PYTHON, "eval_downstream.py",
        "--checkpoint", str(checkpoint),
        "--input-mode", input_mode,
        "--variants", *variants,
        "--variant-root", str(EXPORTS),
        "--split", EVAL["split"],
        "--out-dir", str(SEG_EVAL),
        "--tag", out_tag,
        "--sw-batch-size", str(EVAL["sw_batch_size"]),
        "--overlap", str(EVAL["overlap"]),
    ]
    run(command, step=f"segeval:{input_mode}:{out_tag}", cwd=DOWN_SEG_CWD, force=force,
        log_name=f"segeval_{input_mode}_{out_tag}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["frozen", "trained"], default="frozen")
    parser.add_argument("--variants", nargs="+", default=None)
    parser.add_argument("--input-modes", nargs="+", default=None)
    parser.add_argument("--parallel", type=int, default=PARALLEL)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    ensure_dirs()

    variants = args.variants or DOWNSTREAM["variants"]
    modes = args.input_modes or DOWNSTREAM["input_modes"]

    if args.mode == "frozen":
        for mode in modes:
            tag = DOWNSTREAM["frozen_tags"][mode]
            train_seg("gt", mode, tag, args.force)
            eval_seg(tag, mode, variants, f"frozen_{mode}", args.force)
    else:
        from concurrent.futures import ThreadPoolExecutor

        def chain(variant: str, mode: str) -> None:
            tag = f"cmrg_{mode}_{variant}_{DOWNSTREAM['epochs']}ep"
            train_seg(variant, mode, tag, args.force)
            eval_seg(tag, mode, ["gt", variant], f"trained_{mode}_{variant}", args.force)

        tasks = [(variant, mode) for variant in variants for mode in modes]
        with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
            futures = [pool.submit(chain, variant, mode) for variant, mode in tasks]
            for future in futures:
                future.result()

    print(f"\n[downstream done] mode={args.mode} variants={variants}", flush=True)


if __name__ == "__main__":
    main()
