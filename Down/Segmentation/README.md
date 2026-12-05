# Down/Segmentation — 下游分割验证

冻结一个在 **GT T2**（或 GT T1CE+T2）上训练的 MONAI SegResNet，对所有 T2 变体做零样本推理，
比较 Dice / Surface Dice / HD95 / 检出不变量。协议：**固定权重、不微调**。

## 文件

```
Down/Segmentation/
├── train_segmentation.py     # SegResNet 训练（MONAI 标准管线）
├── eval_downstream.py        # 零样本推理 + 指标 + 配对 Wilcoxon
└── downstream/
    ├── seg_data.py           # BraTS 数据索引、MONAI transforms、变体替换
    ├── seg_inference.py      # 滑窗推理、聚合
    └── seg_metrics.py        # Dice / Surface Dice / HD95 / FP 体积等
```

## 直接运行

```bash
cd Down/Segmentation
source ../../.venv-cmrg/bin/activate

# 1) 训练参考分割器（GT T2 + T1CE）
python train_segmentation.py --input-mode t1ce_t2 --epochs 50 \
  --output-root ../../Ours/outputs/downstream/segmentation --tag cmrg_t1ce_t2_gt_50ep

# 2) 零样本评估全部变体
python eval_downstream.py \
  --checkpoint ../../Ours/outputs/downstream/segmentation/cmrg_t1ce_t2_gt_50ep/checkpoints/best.ckpt \
  --input-mode t1ce_t2 --variants gt lr concat addc addcs --split test \
  --variant-root ../../Ours/outputs/inference/brats1251_exports \
  --out-dir ../../Ours/outputs/downstream/eval --tag frozen_t1ce_t2
```

推荐用编排脚本一次跑两种输入设置：`python ../../Others/pipeline/run_downstream.py --mode frozen`。

## 关键参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--input-mode` | t1ce_t2 | `t1ce_t2`（2 通道）或 `t2_only`（1 通道） |
| `--epochs` | 150（脚本默认；pipeline 传 50） | 统一用 50 |
| `--patch` | 128 128 96 | 训练采样块 |
| `--roi` | 128 128 96 | 推理滑窗 ROI |
| `--batch-size` | 2 | 显存不够降 1 |
| `--num-workers` | 6 | I/O 瓶颈时上调 |
| `--variant` | gt | 训练用的 T2 变体；`gt` 以外需配 `--variant-root` |
| `--split` / `--fold` | 811 / 无 | `811` 指主划分 1001/125/125；PED 用 `5fold --fold 0..4` |
| `--sw-batch-size` | 2 | 推理批；Pro 6000 可用 8 |
| `--overlap` | 0.5 | 滑窗重叠 |

输出：`<out-dir>/<tag>/{per_case.csv,summary.csv}`。

> 注意：`downstream/seg_data.py` 通过 `OURS_ROOT` 定位 `Ours/data/metadata` 与划分 CSV，
> 因此本目录必须与 `Ours/` 同级。
