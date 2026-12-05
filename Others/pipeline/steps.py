"""可复用的实验步骤：训练 / 导出 / 评估。

每个函数返回 (step_name, command, cwd)，供 common.run / run_parallel 调用。
"""

from __future__ import annotations

from pathlib import Path

from config import (
    EVAL,
    EXPORTS,
    METRICS_DIR,
    OTHERS,
    OTHERS_CWD,
    TRAIN,
    VARIANTS,
    WORK1,
    WORK1_CWD,
    WORK1_PYTHON,
)


# ---------------------------------------------------------------- work1（3D）
def train_work1(variant: str, epochs: int, run_root: Path) -> tuple[str, list[str], Path]:
    return (
        f"train:{variant}:{epochs}ep",
        [
            WORK1_PYTHON, "train.py",
            "--group", variant,
            "--epochs", str(epochs),
            "--output-root", str(run_root),
        ],
        WORK1_CWD,
    )


def export_work1(variant: str, run_root: Path, split: str = "test") -> tuple[str, list[str], Path]:
    return (
        f"export:{variant}:{split}",
        [
            WORK1_PYTHON, "scripts/run_sr_inference.py",
            "--run-root", str(run_root),
            "--groups", variant,
            "--split", split,
            "--checkpoint", TRAIN["checkpoint"],
            "--out-root", str(EXPORTS),
        ],
        WORK1_CWD,
    )


# -------------------------------------------------------- Others（2D 外部基线）
def train_external(method: str, epochs: int) -> tuple[str, list[str], Path]:
    return (
        f"train:{method}:{epochs}ep",
        [
            WORK1_PYTHON, str(OTHERS / "train_sr.py"),
            "--method", method,
            "--epochs", str(epochs),
            "--workers", str(EVAL["workers"]),
            "--out-root", str(OTHERS / "runs"),
        ],
        OTHERS_CWD,
    )


def export_external(method: str, split: str = "test") -> tuple[str, list[str], Path]:
    return (
        f"export:{method}:{split}",
        [
            WORK1_PYTHON, str(OTHERS / "export_sr.py"),
            "--method", method,
            "--split", split,
            "--out-root", str(EXPORTS),
            "--skip-existing",
        ],
        OTHERS_CWD,
    )


# -------------------------------------------------------------------- 评估
def evaluate(variant: str, split: str = "test") -> list[tuple[str, list[str], Path]]:
    """标准 / 保真 / 额外 / LPIPS 四套指标，输出到 METRICS_DIR。"""

    metrics_dir = METRICS_DIR if split == "test" else METRICS_DIR.parent / split
    metric_dir = metrics_dir
    metric_dir.mkdir(parents=True, exist_ok=True)

    common = ["--variants", variant, "--split", split]
    return [
        (
            f"std:{variant}:{split}",
            [WORK1_PYTHON, str(OTHERS / "eval_standard.py"), *common,
             "--out-csv", str(metric_dir / f"{variant}__std.csv")],
            OTHERS_CWD,
        ),
        (
            f"fid:{variant}:{split}",
            [WORK1_PYTHON, str(OTHERS / "eval_fidelity_standard.py"), *common,
             "--out-csv", str(metric_dir / f"{variant}__fid.csv")],
            OTHERS_CWD,
        ),
        (
            f"extra:{variant}:{split}",
            [WORK1_PYTHON, str(OTHERS / "eval_extra_metrics.py"), *common,
             "--out-csv", str(metric_dir / f"{variant}__extra.csv")],
            OTHERS_CWD,
        ),
        (
            f"lpips:{variant}:{split}",
            [WORK1_PYTHON, str(OTHERS / "eval_lpips.py"), *common,
             "--out-csv", str(metric_dir / f"{variant}__lpips.csv")],
            OTHERS_CWD,
        ),
    ]
