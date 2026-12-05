# CMRG 迁移手册（环境 → 数据 → 配置 → 验证）

目标机器：**RTX PRO 6000 Blackwell（sm_120）+ 服务器级 CPU + Linux**。
本机联调环境：Windows + RTX 4070（12 GB），Python 3.11.17，torch 2.11.0+cu126，MONAI 1.5.2。

> 重要：**不要修改协议常量**（退化档位、强度映射、划分、随机种子、50 epoch）。
> 这些值一旦变动，与已有结果不可比。可调的参数在第 4 节逐项列出。

---

## 1. 环境安装

### 1.1 主环境（训练 / 导出 / 下游分割）

```bash
cd /path/to/SR

# 1) 建独立环境（不要装进系统 Python）
python3.11 -m venv .venv-cmrg
source .venv-cmrg/bin/activate

# 2) 升级 pip
python -m pip install --upgrade pip setuptools wheel

# 3) 安装主依赖（已内置 cu128 索引与精确版本）
pip install -r env/requirements-ours-cu128.txt
```

`env/requirements-ours-cu128.txt` 的关键版本：

| 包 | 版本 | 说明 |
|---|---|---|
| torch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 | **必须 cu128 才能跑 sm_120（Blackwell）** |
| monai | 1.5.2 | 数据管线、滑窗推理、SegResNet、DiceFocalLoss |
| numpy / pandas / scipy | 2.4.3 / 3.0.2 / 1.17.1 | 若目标镜像无 wheel，允许降到 numpy>=2.0,<3 / pandas>=2.2 / scipy>=1.13，但需重跑一次冒烟 |
| nibabel / scikit-image | 5.4.2 / 0.26.0 | NIfTI 读写、SSIM |
| lpips | 0.1.4 | LPIPS 指标 |

驱动要求：NVIDIA 驱动需支持 CUDA 12.8（R570 及以上）。`nvidia-smi` 右上角显示的 CUDA Version 应 ≥ 12.8。

### 1.2 放射组学环境（独立，必须隔离）

pyradiomics 依赖 numpy<2，与主环境冲突，**必须单开一个环境**：

```bash
conda create -n rad311 -c conda-forge -c radiomics python=3.9 pyradiomics=3.0.1a1 simpleitk pandas
conda activate rad311
pip install -r env/requirements-radiomics.txt
```

### 1.3 激活方式

```bash
# 每次开新终端
cd /path/to/SR
source .venv-cmrg/bin/activate         # 主环境
# 放射组学另开终端： conda activate rad311
```

### 1.4 装完必须验证

```bash
python -c "import torch, monai; \
print('torch', torch.__version__); \
print('cuda', torch.cuda.is_available()); \
print('cap', torch.cuda.get_device_capability()); \
print('gpu', torch.cuda.get_device_name(0)); \
print('monai', monai.__version__)"
```

期望输出：`torch 2.11.0+cu128`、`cuda True`、`cap (12, 0)`、`gpu NVIDIA RTX PRO 6000 Blackwell ...`、`monai 1.5.2`。

再跑一次组件级检查（不训练、不读数据）：

```bash
python Others/pipeline/verify_setup.py
```

期望：四种融合（addcs / addc / concat / target_only）全部 `finite=True`，
参数量约 `0.5927M / 0.5792M / 0.5403M / 0.5403M`，7 个 pipeline 脚本全部 `OK`。

---

## 2. 依赖离线安装（服务器无外网时）

在有网机器上：

```bash
pip download -r env/requirements-ours-cu128.txt -d wheels/
# 或直接保存整份 site-packages： pip freeze > env/freeze-ours.txt（本包已带）
```

服务器上：

```bash
pip install --no-index --find-links wheels/ -r env/requirements-ours-cu128.txt
```

`env/freeze-ours.txt` / `env/freeze-radiomics.txt` 是本机实测的完整包清单，可用于逐一对齐。

---

## 3. 数据放置

**所有原始数据都放在 `Ours/data/raw/` 下**，因为 metadata 里的 `filepath` 是相对 `Ours/` 保存的；
放到别处会导致找不到文件。

```
SR/Ours/data/
├── raw/
│   ├── 2023GLI_Train/
│   │   └── BraTS-GLI-00000-000/
│   │       ├── BraTS-GLI-00000-000-t1c.nii.gz
│   │       ├── BraTS-GLI-00000-000-t1n.nii.gz
│   │       ├── BraTS-GLI-00000-000-t2f.nii.gz
│   │       ├── BraTS-GLI-00000-000-t2w.nii.gz
│   │       └── BraTS-GLI-00000-000-seg.nii.gz
│   ├── 2023MEN_Train/        # 1000 例，结构同上（BraTS-MEN-xxxxx-xxx）
│   ├── 2023MET_Train/        # 165 例，仅迁移验证
│   └── 2023PED_Train/        # 99 例，仅迁移验证（原始包是嵌套目录，需拍平到 case 一层）
└── metadata/
    ├── brats_adult_full_metadata.csv    # GLI
    ├── brats_adult_full_stats.json
    ├── brats_men_metadata.csv           # MEN（自行生成）
    └── brats_men_stats.json
```

要点：

1. 每例一个文件夹，文件夹名 = case_id；四个模态后缀统一为 `-t1c / -t1n / -t2f / -t2w`，标签 `-seg`。
2. 1251 例全部保留（本包不使用 200 例子集）。
3. MEN / MET / PED 请按上面的目录名放；PED 原始压缩包有两层同名嵌套目录，**取最内层 99 个 case 目录**。
4. 划分 CSV 已随包提供（`Ours/experiments/splits/`），**不需要重新划分**：

| 数据集 | 划分文件 | 规模 |
|---|---|---|
| GLI | `BRATS_GLI_1251_1001_125_125_patientgrouped.csv` | train 1001 / val 125 / test 125（患者级 883/125/125） |
| GLI 五折 | `BRATS_GLI_1251_5fold_patientgrouped.csv` | 患者级五折 |
| MEN | `BraTS_MEN_750_125_125_patientgrouped.csv` | 750 / 125 / 125 |
| MET | `BraTS_MET_105_30_30_patientgrouped.csv` | 105 / 30 / 30 |
| PED | `BraTS_PED_5fold_patientgrouped.csv` | 5 折 |

每个 CSV 旁有 `_manifest.json`（含计数与 SHA256），可用于校验拷贝完整性。

### 3.1 生成 metadata

GLI（默认参数）：

```bash
cd Ours
python scripts/build_metadata.py
# 产出 data/metadata/brats_adult_full_metadata.csv + brats_adult_full_stats.json
```

MEN（第二主实验）：

```bash
cd Ours
python scripts/build_metadata.py \
  --raw-root data/raw/2023MEN_Train \
  --output data/metadata/brats_men_metadata.csv \
  --stats-output data/metadata/brats_men_stats.json \
  --dataset-key brats_men --center brats2023_men
```

> `train.py --dataset men` 会读取 `data/metadata/brats_men_metadata.csv` 与
> `experiments/splits/BraTS_MEN_750_125_125_patientgrouped.csv`，无需改其它路径。

如确实需要重新划分（一般不需要）：

```bash
cd Ours
python scripts/make_split_dataset.py --dataset men --root data/raw/2023MEN_Train
python scripts/make_split_dataset.py --dataset met --root data/raw/2023MET_Train
python scripts/make_split_dataset.py --dataset ped --root data/raw/2023PED_Train
```

---

## 4. 配置项逐项说明

### 4.1 `Ours/configs/phase2_mask_preservation_v3.yaml`

| 段落 | 键 | 默认 | 什么时候改 |
|---|---|---|---|
| `runtime` | `num_workers` | 12 | 服务器核数多可 12~16；本地 4070 用 6 |
| | `amp` | true | 保持 true（fp16 混合精度） |
| `data` | `metadata_csv` / `split_file` | GLI 路径 | 一般不改；换数据集用 `train.py --dataset` |
| | `patch_size` | [112,112,112] | 显存不够才降；降了与已有结果不可比 |
| | `use_brain_mask_norm` | true | **不要改**（归一化修复的核心） |
| | `physical_intensity_protocol_v3` | true | **不要改** |
| `model` | `name` | cmrg_lite | 保持 |
| | `fusion_type` | addcs | 主方法；消融由 `train.py` 覆盖为 addc/concat/target_only |
| | `base_channels` | 28 | 容量旋钮；增大参数量与显存 |
| | `use_metadata_film` | true | 元数据 FiLM；关掉属结构改动，需重跑对比 |
| | `use_valid_mask` | true | 保持（脑区外置零） |
| `training` | `epochs` | 50 | 正式实验统一 50；冒烟才用 1 |
| | `batch_size` | 1 | 112³ patch，保持 1 |
| | `lr` / `weight_decay` | 2e-4 / 1e-5 | 不建议改 |
| | `degradation.clinical_profile.epoch_thresholds` | [0,15,30] | **只在改总 epoch 时按比例改**：总 E epoch → [0, 0.3E, 0.6E] |
| | `probabilities` | mild .3 / moderate .5 / severe .2 | 不建议改 |
| `evaluation` | `inference.sw_batch_size` | 8 | 验证期滑窗批大小；OOM 就降到 4 |
| | `inference.roi_size` | [112,112,112] | 与 patch 一致，保持 |
| | `inference.overlap` | 0.5 | 保持（gaussian 融合） |
| `output` | `root` | outputs/runs/... | 实际输出目录由 `train.py --output-root` 指定，此处不生效 |

### 4.2 `Others/pipeline/config.py`（对比/下游/放射组学的总控）

| 键 | 默认 | 说明 |
|---|---|---|
| `WORK1_PYTHON` | `sys.executable` | 主环境解释器；用激活后的 venv 启动即可 |
| `RAD_PYTHON` | `sys.executable` | **必须改成 rad311 的 python 绝对路径**，否则放射组学跑不了 |
| `TRAIN["epochs"]` | 50 | 所有方法统一 50（含外部基线），保证公平 |
| `TRAIN["patch"]` | [112,112,112] | 与 Ours 一致 |
| `TRAIN["checkpoint"]` | best_fullval_ssim.ckpt | 导出用的 checkpoint 名 |
| `EVAL["roi"]` | [128,128,96] | 下游分割的滑窗 ROI |
| `EVAL["sw_batch_size"]` | 8 | 下游推理批；Pro 6000 可用 8~12 |
| `EVAL["workers"]` | 16 | dataloader 进程数；I/O 瓶颈时往上加 |
| `VARIANTS["ours"]` | addcs | 主方法目录名 |
| `VARIANTS["compare"]` | 6 个基线 | 想少跑可删列表项 |
| `PARALLEL` | 2 | 外部基线并发数；显存/CPU 够可 3 |

### 4.3 不能动的协议常量

- 退化：`sinc_hamming` PSF + 零阶保持 + Rician 噪声 + 三档课程 mild/moderate/severe。
- 强度：`physical_intensity_protocol_v3`。
- 划分：患者级，test 患者对训练严格不可见。
- 指标：GT 脑掩膜 skull-strip；PSNR `MAX=1`；SSIM 逐切片 2D `win=7`，轴位/冠状/矢状三方向。
- 所有方法（Ours / 外部基线 / 消融）共用同一退化观测与同一 epoch 预算。

---

## 5. 迁移验收（服务器上按顺序执行）

```bash
cd Others/pipeline

# 0) 组件级自检（1 分钟）
python verify_setup.py

# 0.5) 数据完整性检查（需要原始数据已在位；约 1~2 分钟）
cd ../../Ours && python scripts/preflight.py && cd ../Others/pipeline

# 1) 端到端冒烟：20 例训练 1 epoch、4 例验证、2 例 test 导出、标准指标 2 行
python run_smoke.py --force
# 通过标准：日志出现 loss 下降；Ours/outputs/inference/brats1251_exports/ 下
#           存在 2 个 addcs 的 *_t2_sr.nii.gz；metrics/test/addcs__std_smoke.csv 有 2 行

# 2) 主实验
python run_main.py --epochs 50

# 3) 消融
python run_ablation.py --epochs 50

# 4) 对比
python run_compare.py --epochs 50 --parallel 2

# 5) 下游 + 放射组学 + 汇总
python run_downstream.py --mode frozen
python run_radiomics.py
python run_report.py
```

所有步骤都有断点标记（`Others/runs/_markers/`），中断后重跑会跳过已完成步骤；
要强制重跑加 `--force`。

---

## 6. 运行时间预估（RTX PRO 6000 Blackwell）

本机 4070 实测基准（可直接复现）：

| 项目 | 实测 |
|---|---|
| 纯计算单步（112³，AMP，不含取数） | 425 ms/iter |
| 端到端单步（含 DataLoader，12 worker） | 约 1.0~1.5 s/iter（I/O 明显是瓶颈） |
| 单例整卷滑窗前向 | 约 20 s（sw_batch=8） |
| 单例验证总耗时（前向 + 指标 + 可视化） | 约 30 s |
| `run_smoke.py`（20 例训练 1 epoch + 4 例验证 + 2 例导出 + 指标） | 约 9 min |

Pro 6000 的算力约为 4070 的 3~4 倍；下列为**估算**，不是实测：

| 步骤 | 估算 | 说明 |
|---|---|---|
| CMRG 训练 50 epoch（1001 例） | 10~18 h | 每 epoch 约 15~25 min；每 5 epoch 验证 125 例 |
| 单次验证（125 例整卷滑窗） | 20~40 min | 共 10 次；I/O 与 CPU 指标占大头 |
| test 导出（125 例 × 1 变体） | 15~25 min | 6 个变体串行约 1.5~2.5 h |
| 6 个外部基线（50 epoch × 6，并发 2） | 10~20 h | 2D 网络单步更轻，但方法多 |
| 下游分割训练（1 个设置，50 epoch） | 6~10 h | SegResNet + 1001 例 + patch 112³；两种输入设置各一次 |
| 下游零样本推理（5 变体 × 125 例） | 1~2 h | I/O 是瓶颈，可加 `EVAL["workers"]` |
| 放射组学（5 变体 × 125 例） | 1~2 h | CPU 密集，`--workers` 可调 |

> 结论：总时长的大头是**数据读取**和**反复的全量验证**，GPU 不是瓶颈。
> 把 `Ours/data` 放在本地 NVMe、`runtime.num_workers` 设 12~16，比换卡更有效。

建议在 `tmux` / `nohup` 下运行长任务：

```bash
tmux new -s cmrg
source .venv-cmrg/bin/activate
cd Others/pipeline && python run_main.py --epochs 50 2>&1 | tee main.log
```

---

## 7. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `CUDA error: no kernel image is available` | torch 不是 cu128 构建 | 重装 `torch==2.11.0+cu128`；确认 `torch.cuda.get_device_capability()==(12,0)` |
| `NVIDIA driver too old` | 驱动 < R570 | 升级驱动 |
| `numpy` 版本冲突 / `pyradiomics` 报错 | 装进了主环境 | 放射组学必须用 rad311 独立环境 |
| 验证 OOM | `sw_batch_size` 太大 | 降到 4；`runtime.num_workers` 降到 8 |
| DataLoader 卡住 | 磁盘 I/O | 增强 `num_workers`；把数据放在本地 NVMe 而非网络盘 |
| `Configured split file not found` | `--dataset` 与 CSV 不匹配 | 确认 `Ours/experiments/splits/` 下有对应 CSV |
| `filepath` 找不到 | 数据没放在 `Ours/data/raw/` | 按第 3 节移动数据后重新生成 metadata |
| 训练 loss 在 epoch 10 / 30 附近跳变 | 课程解锁（mild→moderate→severe） | **正常现象**，不要中断 |
