## Private code snapshot

This snapshot contains CMRG-Net source code, configurations, dependencies, and evaluation scripts. Dataset files, case-level split lists, trained weights, and experiment outputs are excluded. Some baseline scripts expect external implementations under Others/third_party. Obtain those implementations from their original sources before running those baselines. The migration notes below describe the original internal package layout.

# CMRG（Cross Modal Reference-Guide）迁移包

BraTS 各向异性厚层 T2 超分 + 参考引导（T1CE 为参考）项目的可迁移代码包。
本包**只含代码与划分文件**，不含任何原始数据、checkpoint、导出体数据或历史结果。

## 目录

```
SR/
├── Ours/                 # 我们的方法与主实验（CMRG / CMCS）
│   ├── configs/          # 唯一训练配置 phase2_mask_preservation_v3.yaml
│   ├── src/              # 模型、数据、训练、评估、可视化
│   ├── scripts/          # 元数据构建 / 划分 / SR 导出 / 保真评估 / 反归一化
│   ├── experiments/splits/  # GLI(1001/125/125)、GLI 五折、MEN、MET、PED 划分 + manifest
│   ├── train.py          # 主训练入口（主方法 + 消融 + 外部基线）
│   ├── requirements.txt  # 主环境依赖（简版，完整版见 env/）
│   ├── data/             # 【运行时创建】原始数据与元数据
│   └── outputs/          # 【运行时创建】runs / inference / downstream
│
├── Others/               # 对比实验（6 个外部 SR 基线）+ 四套指标 + 汇总报告
│   ├── train_sr.py / export_sr.py / methods/ / third_party/
│   ├── eval_standard.py / eval_fidelity_standard.py / eval_extra_metrics.py / eval_lpips.py
│   ├── profile_cmrg.py / verify_addc_equivalence.py
│   └── pipeline/         # 一条命令跑完整条实验链（6 个脚本，见 pipeline/README.md）
│
├── Down/                 # 下游验证
│   ├── Segmentation/     # MONAI SegResNet 训练 + 零样本评估（含 downstream/ 库）
│   └── Radiomics/        # pyradiomics ICC / CCC 一致性评估
│
├── env/                  # 依赖清单（主环境 cu128 / 精确版本 / 放射组学）
└── docs/MIGRATION_zh.md  # 详细迁移说明（先读这个）
```

## 三条实验链

| 链 | 入口 | 产物位置 |
|---|---|---|
| 主实验（CMRG） | `Others/pipeline/run_main.py` | `Ours/outputs/runs`、`Ours/outputs/inference`、`Others/runs/metrics` |
| 消融（concat/addc/addcs） | `Others/pipeline/run_ablation.py` | 同上 |
| 对比（6 个外部基线） | `Others/pipeline/run_compare.py` | 同上 |
| 下游分割 | `Others/pipeline/run_downstream.py` | `Ours/outputs/downstream` |
| 放射组学 | `Others/pipeline/run_radiomics.py` | `Ours/outputs/downstream/radiomics` |
| 汇总报告 | `Others/pipeline/run_report.py` | `Others/runs/report` |

## 快速开始（服务器）

```bash
cd /path/to/SR
python3.11 -m venv .venv-cmrg
source .venv-cmrg/bin/activate
pip install --upgrade pip
pip install -r env/requirements-ours-cu128.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())"
# 期望：2.11.0+cu128 True (12, 0)   ← Blackwell / sm_120

# 数据放好后（见 docs/MIGRATION_zh.md 第 3 节）
cd Others/pipeline
python run_smoke.py          # 迁移验收：1 epoch + 4 例验证 + 2 例导出 + 指标
python run_main.py --epochs 50
python run_ablation.py --epochs 50
python run_compare.py --epochs 50
python run_downstream.py --mode frozen
python run_radiomics.py
python run_report.py
```

**先读**：[docs/MIGRATION_zh.md](docs/MIGRATION_zh.md)（环境、数据放置、配置项逐一解释）。
**每条命令的参数**：[Others/pipeline/README.md](Others/pipeline/README.md)。
