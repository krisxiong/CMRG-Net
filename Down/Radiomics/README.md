# Down/Radiomics — 放射组学一致性

量化 SR 输出相对 GT 的放射组学特征可重复性（ICC / CCC）。ROI 始终用 **GT 肿瘤掩膜**，
所有变体共用同一强度映射，避免把归一化差异当成"特征差异"。

## 运行

需要 **rad311** 环境（pyradiomics，见 `docs/MIGRATION_zh.md` 1.2 节）：

```bash
cd Down/Radiomics
conda activate rad311

# 1) 提取（按变体 + 例断点续跑）
python eval_radiomics.py extract \
  --variants gt lr concat addc addcs --split test --workers 8 \
  --parts-dir ../../Ours/outputs/downstream/radiomics/_parts \
  --merge-out ../../Ours/outputs/downstream/radiomics/radiomics_features_test.csv

# 2) 统计
python eval_radiomics.py analyze \
  --features ../../Ours/outputs/downstream/radiomics/radiomics_features_test.csv
```

推荐：`python ../../Others/pipeline/run_radiomics.py`（自动串两步；记得把 `config.py` 的
`RAD_PYTHON` 指到 rad311 的 python）。

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--variants` | gt lr edsr … concat addc addcs | 参与评估的变体（目录名 = 导出目录名） |
| `--split` | test | `val` / `test` |
| `--max-cases` | 无 | 调试用，只跑前 N 例 |
| `--workers` | 8 | 进程数 |
| `--force` | 关 | 重算已有分片 |
| `--parts-dir` | `RUNS/_parts` | 分片目录 |
| `--merge-out` | `RUNS/radiomics_features_<split>.csv` | 合并输出 |

## 特征与统计口径

- Original 图像类型，IBSI 兼容：`binWidth=0.25`，不重采样（体数据已 1 mm 各向同性）；
- 特征类：firstorder / GLCM / GLRLM / GLSZM / GLDM / NGTDM；
- **不含 shape**：所有变体掩膜相同，shape 恒等（ICC=1），无信息量；
- ROI：WT = seg>0，TC = {1,3}，ET = {3}；
- ICC(2,1) 双向随机效应、绝对一致、单测量；另给 Lin's CCC。

输出：`radiomics_features_test.csv`、`radiomics_summary_test127.csv`。
