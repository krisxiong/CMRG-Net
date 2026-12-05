# 实验编排命令说明（Others/pipeline）

统一入口：所有命令都在 `Others/pipeline/` 目录下执行，使用**激活后的主环境 python**：

```bash
cd SR/Others/pipeline
source ../../.venv-cmrg/bin/activate
```

公共机制：

- 断点标记：每步成功后在 `Others/runs/_markers/<step>.done` 落标记；重跑自动跳过，`--force` 强制重跑。
- 日志：`Others/runs/logs/<step>.log`（并发步骤为 `par_<step>.log`）。
- 命令实际以子进程执行，cwd 自动切到 `Ours/` 或 `Others/` 或 `Down/...`，无需手动 cd。
- 所有路径、epoch、变体名集中在 `config.py`，**改配置只改那一个文件**（详见 `docs/MIGRATION_zh.md` 4.2 节）。

---

## 1. `run_smoke.py` — 迁移验收

```bash
python run_smoke.py [--force] [--cases 2]
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--force` | 关 | 忽略已有标记，全部重跑 |
| `--cases` | 2 | 导出并评估的 test 例数（取 test 划分前 N 例） |

执行内容：`train.py --group addcs --epochs 1 --max-val-cases 4` → `run_sr_inference.py --max-cases 2` → `eval_standard.py --max-cases 2`。

通过标准：
1. `Ours/outputs/runs/_smoke/addcs/.../progress.log` 有 loss 记录且非 NaN；
2. `Ours/outputs/inference/brats1251_exports/addcs/` 下出现 2 个 `*_t2_sr.nii.gz`；
3. `Others/runs/metrics/test/addcs__std_smoke.csv` 有 2 行。

失败时先看 `Others/runs/logs/smoke_*.log`。

> 修改点：想把冒烟放到 MEN，编辑 `config.py` 的 `SPLIT_FILE`/`EXPORTS` 不适用——
> 冒烟固定走 `train.py --dataset full`。MEN 直接跑正式命令即可。

---

## 2. `run_main.py` — 主实验（CMRG / CMCS）

```bash
python run_main.py [--epochs 50] [--force]
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--epochs` | `TRAIN["epochs"]` = 50 | 训练轮数。**正式结果必须 50**；改小只用于调试，且与正式结果不可比 |
| `--force` | 关 | 重跑训练/导出/评估 |

链路：`train.py --group addcs` → `scripts/run_sr_inference.py --groups addcs` → 四套指标
（`eval_standard` / `eval_fidelity_standard` / `eval_extra_metrics` / `eval_lpips`）。

产物：
- `Ours/outputs/runs/cmrg_addcs_50ep/addcs/phase2_mask_preservation_v3/<timestamp>/checkpoints/best_fullval_ssim.ckpt`
- `Ours/outputs/inference/brats1251_exports/addcs/*_t2_sr.nii.gz`（另含 `gt/`、`baseline/`、`seg/`）
- `Others/runs/metrics/test/addcs__{std,fid,extra,lpips}.csv`

怎么改：
- 换数据集 → 目前 `run_main` 固定 GLI，MEN 请直接手跑：
  `cd Ours && python train.py --group addcs --dataset men --epochs 50 --output-root outputs/runs/cmrg_men_addcs_50ep`
  然后用 `scripts/run_sr_inference.py --dataset men --out-root outputs/inference/brats_men_exports`。
- 换方法名/目录名 → `config.py` 的 `VARIANTS["ours"]`。
- 换 checkpoint → `TRAIN["checkpoint"]`（默认 `best_fullval_ssim.ckpt`）。

---

## 3. `run_ablation.py` — 消融（concat / addc / addcs）

```bash
python run_ablation.py [--epochs 50] [--variants concat addc addcs] [--parallel 2] [--force]
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--epochs` | 50 | 与主实验一致 |
| `--variants` | `VARIANTS["ablation"]` = `concat addc addcs` | 想只补一个变体就只列它 |
| `--parallel` | `PARALLEL` = 2 | 同时跑几个变体；每个变体占一张卡的大部分显存，单卡建议 1~2 |
| `--force` | 关 | 已完成的变体默认跳过（addcs 若已被 `run_main` 跑过会自动复用） |

每个变体：训练 → test 导出 → 四套指标，与主实验完全同一协议。
产物在 `Ours/outputs/runs/cmrg_<variant>_50ep/`。

> 加新消融变体的完整步骤：
> 1. `Ours/src/models/cmrg.py` 的 `FUSION_TYPES` 加名字，`forward` 加分支；
> 2. `Ours/train.py` 的 `GROUPS` 加一项（含 `model.fusion_type=...` 覆盖）；
> 3. `Ours/scripts/run_sr_inference.py` 的 `GROUP_OVERRIDES` 加同一项；
> 4. `config.py` 的 `VARIANTS["ablation"]` 和 `paper_names` 加名字；
> 5. 在 `Ours/scripts/eval_fidelity.py`、`Others/eval_*.py`、`Down/Segmentation/eval_downstream.py`
>    的变体列表里加名字（导出目录名 = 变体名）。

---

## 4. `run_compare.py` — 6 个外部 SR 基线

```bash
python run_compare.py [--epochs 50] [--methods edsr minet dcamsr mccdic sanet a2cdic] [--parallel 2] [--force]
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--epochs` | 50 | 外部基线与 Ours 使用同一 epoch 预算（公平性要求） |
| `--methods` | `VARIANTS["compare"]` | 只跑其中几个时列出，如 `--methods edsr minet` |
| `--parallel` | 2 | 方法级并发；2D 基线显存小，可 3~4 |
| `--force` | 关 | 已完成方法跳过 |

链路：`train_sr.py --method X` → `export_sr.py --method X` → 四套指标。
产物：`Others/runs/<method>/...`、`Ours/outputs/inference/brats1251_exports/<method>/`、
`Others/runs/metrics/test/<method>__*.csv`。

注意：外部基线是**原生 2D 网络**，在冠状面（含 Z 轴）上训练/推理，不改成 3D；
退化算子直接复用 `Ours/src/data/degradation.py`（只读导入，保证与主方法同一观测）。

---

## 5. `run_downstream.py` — 下游分割（Down/Segmentation）

```bash
python run_downstream.py [--mode frozen|trained] [--variants ...] [--input-modes t1ce_t2 t2_only] [--parallel 2] [--force]
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--mode frozen` | 默认 | **推荐**：只用 GT 训练一个分割器，冻结后对所有 T2 变体零样本推理 |
| `--mode trained` | | 每个变体各训一个分割器（更贵，只做补充实验） |
| `--variants` | `gt lr concat addc addcs` | 只评估部分变体时列出 |
| `--input-modes` | `t1ce_t2 t2_only` | 两种输入设置各跑一遍 |
| `--parallel` | 2 | 仅 `trained` 模式生效 |
| `--force` | 关 | 重跑 |

`frozen` 模式流程（每种输入设置）：
1. `Down/Segmentation/train_segmentation.py --variant gt --epochs 50 --tag cmrg_<mode>_gt_50ep`
2. `Down/Segmentation/eval_downstream.py --variants gt lr concat addc addcs`

产物：
- `Ours/outputs/downstream/segmentation/<tag>/checkpoints/best.ckpt`
- `Ours/outputs/downstream/eval/frozen_<mode>/{per_case.csv,summary.csv}`

怎么改：
- 训练轮数 → `config.py` 的 `DOWNSTREAM["epochs"]`（默认 50）
- patch / ROI / worker → `DOWNSTREAM["patch"]` / `["roi"]` / `["workers"]`
- 冻结权重 tag → `DOWNSTREAM["frozen_tags"]`（tag 改了会重新训练）

---

## 6. `run_radiomics.py` — 放射组学一致性（Down/Radiomics）

```bash
python run_radiomics.py [--variants gt lr concat addc addcs] [--split test] [--workers 8] [--force]
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--variants` | `RADIOMICS["variants"]` | 参与 ICC 的变体 |
| `--split` | `test` | 评估划分 |
| `--workers` | 8 | 进程数；CPU 核多可上调 |
| `--force` | 关 | 已完成（按变体+例）默认跳过 |

**前置条件**：`config.py` 的 `RAD_PYTHON` 必须指向 rad311 环境的 python，例如
`RAD_PYTHON = "/opt/conda/envs/rad311/bin/python"`。

两步：
1. `extract`：对 GT 肿瘤掩膜内的体素提取 firstorder / GLCM / GLRLM / GLSZM / GLDM / NGTDM 特征
   （固定 binWidth=0.25，不做重采样；shape 特征因掩膜相同而无意义，已排除）；
2. `analyze`：ICC(2,1) 绝对一致单测量 + Lin's CCC。

产物：`Ours/outputs/downstream/radiomics/radiomics_features_test.csv`、
`radiomics_summary_test127.csv`、`_parts/`（可断点续跑的中间结果）。

---

## 7. `run_report.py` — 汇总报告

```bash
python run_report.py [--baseline edsr]
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--baseline` | 自动（PSNR 最高的外部方法） | 指定"主方法 vs 最强基线"配对比较的基线 |

读取 `Others/runs/metrics/test/<variant>__{std,fid,extra,lpips}.csv`，输出：
- `Others/runs/report/comparison_test.csv`（对比表）
- `Others/runs/report/ablation_test.csv`（消融表）
- `Others/runs/report/paired_<variant>_vs_concat.csv`、`paired_ours_vs_<baseline>.csv`（Wilcoxon 配对）
- `Others/runs/report/report_zh.md`（中文汇总）

要求：四个指标 CSV 至少各有一个变体存在，否则会提示"没有找到任何指标文件"。

---

## 8. 底层脚本速查（不改 pipeline 时直接调用）

| 脚本 | 关键参数 | 作用 |
|---|---|---|
| `Ours/train.py` | `--group` / `--groups` / `--epochs` / `--dataset full|men` / `--output-root` / `--max-val-cases` | 单组/多组训练 |
| `Ours/scripts/run_sr_inference.py` | `--run-root` / `--groups` / `--split` / `--dataset` / `--checkpoint` / `--out-root` / `--max-cases` | 导出 SR 体数据 |
| `Ours/scripts/eval_fidelity.py` | `--variants` / `--export-root` / `--split` / `--max-cases` / `--out-csv` | 保真/伪结构审计（CPU） |
| `Ours/scripts/visualize_gates.py` | `--variants` / `--run-root` / `--variant-run` / `--split` / `--cases` / `--mode full\|patch` / `--best-only` / `--smooth` / `--out-root` | 门控/重建可视化，输出论文图 |
| `Ours/scripts/build_metadata.py` | `--raw-root` / `--output` / `--stats-output` / `--dataset-key` / `--center` | 生成 metadata |
| `Ours/scripts/make_split_dataset.py` | `--dataset men|met|ped` / `--root` / `--seed` | 生成 MEN/MET/PED 划分 |
| `Others/train_sr.py` | `--method` / `--epochs` / `--patch-size` / `--workers` / `--out-root` | 外部基线训练 |
| `Others/export_sr.py` | `--method` / `--split` / `--out-root` / `--skip-existing` | 外部基线导出 |
| `Down/Segmentation/train_segmentation.py` | `--input-mode` / `--epochs` / `--patch` / `--roi` / `--variant` / `--variant-root` / `--tag` / `--output-root` | 分割器训练 |
| `Down/Segmentation/eval_downstream.py` | `--checkpoint` / `--input-mode` / `--variants` / `--variant-root` / `--split` / `--sw-batch-size` / `--overlap` / `--tag` | 零样本分割评估 |
| `Down/Radiomics/eval_radiomics.py` | `extract|analyze` + `--variants` / `--split` / `--workers` / `--parts-dir` / `--merge-out` | 放射组学 |
