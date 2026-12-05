"""集中配置：迁移后**只改这一个文件**。

目录约定：
  Ours/       我们的方法（CMRG/CMCS）、训练/导出/保真评估代码与结果
  Others/     外部对比基线、四套指标、汇总报告
  Down/       下游验证（Segmentation / Radiomics）
"""

from __future__ import annotations

import sys
from pathlib import Path

# --------------------------------------------------------------------- 路径
PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORK1 = PROJECT_ROOT / "Ours"
OTHERS = PROJECT_ROOT / "Others"
DOWN = PROJECT_ROOT / "Down"

# 三个解释器：服务器上按实际环境改
PYTHON = sys.executable
WORK1_PYTHON = PYTHON      # torch + monai（SR 训练 / 导出 / 下游分割）
RAD_PYTHON = PYTHON        # pyradiomics + SimpleITK（放射组学）

WORK1_CWD = WORK1
OTHERS_CWD = OTHERS
DOWN_SEG_CWD = DOWN / "Segmentation"
DOWN_RAD_CWD = DOWN / "Radiomics"

SPLIT_FILE = WORK1 / "experiments" / "splits" / "BRATS_GLI_1251_1001_125_125_patientgrouped.csv"
METADATA_FILE = WORK1 / "data" / "metadata" / "brats_adult_full_metadata.csv"
EXPORTS = WORK1 / "outputs" / "inference" / "brats1251_exports"
WORK1_RUNS = WORK1 / "outputs" / "runs"

OTHERS_RUNS = OTHERS / "runs"
METRICS_DIR = OTHERS_RUNS / "metrics" / "test"
REPORT_DIR = OTHERS_RUNS / "report"
MARKER_DIR = OTHERS_RUNS / "_markers"
LOG_DIR = OTHERS_RUNS / "logs"

SEG_ROOT = WORK1 / "outputs" / "downstream" / "segmentation"
SEG_EVAL = WORK1 / "outputs" / "downstream" / "eval"
RAD_ROOT = WORK1 / "outputs" / "downstream" / "radiomics"

# ------------------------------------------------------------------ 训练协议
# 注意：以下值改动后与已有结果不可比，非必要不要动
# 50 epoch：本地 20ep 时验证指标在 ep15 后基本收敛，但按"充足训练"要求统一拉到 50，
# 外部基线与 Ours 使用同一数值，保持对比公平。
TRAIN = {
    "epochs": 50,
    "seed": 42,
    "patch": [112, 112, 112],
    "val_every": 5,
    "checkpoint": "best_fullval_ssim.ckpt",
}

# ------------------------------------------------------------------ 推理/评估
EVAL = {
    "split": "test",
    "roi": [128, 128, 96],
    "overlap": 0.5,
    "sw_batch_size": 8,      # 4070 上为 2/4；Pro 6000 可 8~12
    "workers": 16,
}

# -------------------------------------------------------------------- 变体名
VARIANTS = {
    "ours": "addcs",
    "channel_only": "addc",
    "concat": "concat",
    "compare": ["edsr", "minet", "dcamsr", "mccdic", "sanet", "a2cdic"],
    "ablation": ["concat", "addc", "addcs"],
    "paper_names": {
        "addcs": "CMRG (CMCS)",
        "addc": "CMRG (channel only)",
        "concat": "concat fusion",
        "gt": "GT",
        "lr": "LR",
        "edsr": "EDSR",
        "minet": "MINet",
        "dcamsr": "DCAMSR",
        "mccdic": "MC-CDic",
        "sanet": "SANet",
        "a2cdic": "A2-CDic",
    },
}

# ------------------------------------------------------------------- 下游验证
DOWNSTREAM = {
    "input_modes": ["t1ce_t2", "t2_only"],
    "epochs": 50,
    "patch": [112, 112, 96],
    "roi": [112, 112, 96],
    "workers": 8,
    "variants": ["gt", "lr", "concat", "addc", "addcs"],
    "frozen_tags": {
        "t1ce_t2": "cmrg_t1ce_t2_gt_50ep",
        "t2_only": "cmrg_t2_only_gt_50ep",
    },
}

# --------------------------------------------------------------------- 放射组学
RADIOMICS = {
    "variants": ["gt", "lr", "concat", "addc", "addcs"],
    "workers": 8,
    "script": DOWN / "Radiomics" / "eval_radiomics.py",
    "parts_dir": RAD_ROOT / "_parts",
}

# ----------------------------------------------------------------------- 并发
PARALLEL = 2
