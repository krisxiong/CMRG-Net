# Ours — CMRG 主方法与主实验代码

模型：`src/models/cmrg.py`（`CMRGNet`，0.5927M 参数）。
四种融合变体（`model.fusion_type`）：

| fusion_type | 含义 | 角色 |
|---|---|---|
| `addcs` | 跨模态通道+空间门控（CMCS） | **主方法 CMRG** |
| `addc` | 仅通道门控 | 消融 |
| `concat` | 1×1×1 拼接投影 | 消融 |
| `target_only` | 无参考分支 | 消融 |

## 目录

```
Ours/
├── configs/phase2_mask_preservation_v3.yaml   # 唯一训练配置
├── src/
│   ├── models/cmrg.py + blocks/               # CMRGNet、AdditiveChannel/SpatialGate 等
│   ├── data/                                  # BraTS 数据集、临床退化、课程调度
│   ├── trainers/phase2_trainer.py             # 训练循环、损失、验证
│   ├── evaluation/                            # 指标、滑窗推理
│   ├── losses/                                # 重建 / SSIM / 边缘 / 病灶损失
│   └── visualization/                         # 训练可视化
├── scripts/
│   ├── build_metadata.py                      # 生成 metadata（GLI/MEN）
│   ├── make_split_dataset.py                  # MEN/MET/PED 患者级划分
│   ├── run_sr_inference.py                    # 导出 SR 体数据
│   ├── visualize_gates.py                     # 门控 / 重建可视化（论文图）
│   ├── make_report_figures.py                 # 汇报图：训练曲线 + 定性/误差对比
│   ├── eval_fidelity.py                       # 保真/伪结构审计
│   └── denormalize_exports.py                 # 归一化空间 → 原始 T2 强度
├── experiments/splits/                        # 划分 CSV + manifest
├── train.py                                   # 训练入口
└── data/ / outputs/                           # 运行时目录（不随包分发）
```

## 训练

```bash
cd Ours
python scripts/preflight.py                 # 环境 + 数据完整性检查（需数据已放置）
python train.py --group addcs --epochs 50 --output-root outputs/runs/cmrg_addcs_50ep
python train.py --dataset men --group addcs --epochs 50 --output-root outputs/runs/cmrg_men_addcs_50ep
```

- `--group`：`addcs / addc / concat / target_only / baseline`
- `--dataset`：`full`（GLI 1251，默认）/ `men`（MEN 1000）
- 每组输出独立子目录；每 5 epoch 全量验证，保存 `best_fullval_ssim.ckpt` / `latest.ckpt` / `best_loss.ckpt`
- 断点续跑：`output.overwrite=false`，同一 `--output-root` 重跑会自动跳过已完成 epoch

## 导出（给下游用）

```bash
python scripts/run_sr_inference.py \
  --run-root outputs/runs/cmrg_addcs_50ep \
  --groups addcs concat addc \
  --split test \
  --out-root outputs/inference/brats1251_exports
```

产出 `addcs/`（SR）、`gt/`（HR 参考）、`baseline/`（LR 插值）、`seg/`（GT 标签），affine 与原 T2 一致。

## 门控可视化

```bash
# 整脑、自动挑 PSNR 最好的一例、显示做平滑（论文单图）
python scripts/visualize_gates.py --variants addcs \
    --run-root outputs/runs/cmrg_addcs_50ep --split val --cases 5 \
    --mode full --best-only --smooth 1.0

# 多变体并排（每个变体各自的 run 目录）
python scripts/visualize_gates.py --variants addcs addc concat \
    --variant-run addcs=outputs/runs/cmrg_addcs_50ep \
    --variant-run addc=outputs/runs/cmrg_addc_50ep \
    --variant-run concat=outputs/runs/cmrg_concat_50ep \
    --split val --cases 5 --mode full --best-only --smooth 1.0
```

关键参数：
- `--mode full|patch`：`full` 整卷前向（155×240×240，整脑图；4070 12 GB 实测可跑）；`patch` 为肿瘤中心 112³ 固定块
- `--best-only`：先按 PSNR 评估前 `--cases` 例，只输出最好的一例
- `--smooth`：门控**显示**用高斯 sigma（只影响出图，不改统计）
- `--no-underlay`：门控图**不叠加灰度底图**，只显示门控本身（避免底色干扰读色）

产物（`outputs/figures/gates/`）：
- `recon_views.png`：LR / 重建 / GT / |误差| 三方向
- `gate_spatial_scale{1,2,3}.png`：单尺度空间门控（上排叠加、下排门控本身，色标 0–p99）
- `gate_scales.png`：**三个尺度合图**（行=scale1/2/3，列=三方向）
- `channel_gate.png`：各尺度通道门控条形图
- `comparison_<case>.png`：多变体并排
- `gate_stats.csv`：各尺度门控统计

说明：只有 `addcs` 有真实空间门控；`addc` 只有通道向量（空间项恒为 1），`concat`/`target_only` 门控全零，脚本会自动跳过空间门控图并提示。

## 汇报图（训练曲线 + 定性对比）

```bash
python scripts/make_report_figures.py --task all
python scripts/make_report_figures.py --task qualitative --pick-largest
python scripts/make_report_figures.py --task method-compare --search 25
python scripts/make_report_figures.py --task degradation
python scripts/make_report_figures.py --task worst --worst-count 3
```

产物在 `outputs/figures/report/`：
- `training_curves.png`：各变体验证 PSNR / SSIM / 训练损失随 epoch
- `qualitative_<case>.png`：GT / LR / concat / addc / addcs 三方向切片
- `error_<case>.png`：各变体相对 GT 的误差图（共享色标 0–p99.5）
- `methods_<case>.png`：GT / LR / 6 个外部基线 / CMRG 九行对比 + 病灶放大列，行标注逐例 PSNR
- `degradation_<case>.png`：HR 与 mild / moderate / severe 三档退化观测（脑掩膜内显示）
- `failure_top1..3_<case>.png`：PSNR 最差的三例，GT / LR / CMRG / 误差四行

`--pick-largest` 自动挑肿瘤体积最大的一例；`method-compare` 自动挑「Ours 领先最强基线最多」的中等病灶病例。

## 说明

- 训练目标：T2；参考模态：T1CE（`data.reference_primary_modality`）。
- 退化：各向异性厚层（sinc-hamming PSF + 零阶保持 + Rician 噪声），课程 mild/moderate/severe，
  阈值 `[0, 15, 30]`（对应 50 epoch）。
- 归一化：脑掩膜 z-score（`use_brain_mask_norm`），不要改回全局非零归一化。
