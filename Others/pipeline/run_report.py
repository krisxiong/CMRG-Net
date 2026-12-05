"""汇总所有指标，生成对比表、消融表、配对显著性与中文报告。

    python pipeline/run_report.py

输入：Others/runs/metrics/test/<variant>__{std,fid,extra,lpips}.csv
输出：Others/runs/report/{comparison_test.csv, ablation_test.csv, paired_*.csv, report_zh.md}
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import EVAL, METRICS_DIR, REPORT_DIR, VARIANTS

STD = ["psnr_whole", "psnr_brain", "ssim_axial", "ssim_coronal", "ssim_sagittal"]
FID = ["hfen_brain", "gcc_brain", "edge_fn_rate", "hist_js"]
EXTRA = ["rmse", "mae", "nrmse", "gmsd_similarity", "ms_ssim", "edge_precision", "edge_recall", "edge_f1"]
LOWER_BETTER = {
    "hfen_brain", "edge_fn_rate", "hist_js", "rmse", "mae", "nrmse", "lpips",
    "edge_fp_rate", "blob_excess",
}
# 指标中文名
NAMES = {
    "psnr_whole": "PSNR 全图 ↑", "psnr_brain": "PSNR 脑内 ↑",
    "ssim_axial": "SSIM 轴位 ↑", "ssim_coronal": "SSIM 冠状 ↑", "ssim_sagittal": "SSIM 矢状 ↑",
    "hfen_brain": "HFEN ↓", "gcc_brain": "GCC ↑", "edge_fn_rate": "边缘漏检率 ↓", "hist_js": "直方图 JS ↓",
    "rmse": "RMSE ↓", "mae": "MAE ↓", "nrmse": "NRMSE ↓", "gmsd_similarity": "GMSD ↑",
    "ms_ssim": "MS-SSIM ↑", "edge_precision": "边缘 P ↑", "edge_recall": "边缘 R ↑",
    "edge_f1": "边缘 F1 ↑", "lpips": "LPIPS ↓",
}


def _read(variant: str, kind: str) -> pd.DataFrame | None:
    path = METRICS_DIR / f"{variant}__{kind}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_variant(variant: str) -> tuple[pd.DataFrame | None, list[str]]:
    std, fid, extra, lp = (_read(variant, k) for k in ("std", "fid", "extra", "lpips"))
    base = std if std is not None else fid
    if base is None:
        return None, []
    merged = base.set_index("case_id")
    columns = []
    for frame, cols in ((std, STD), (fid, FID), (extra, EXTRA), (lp, ["lpips"])):
        if frame is None:
            continue
        for column in cols:
            if column in frame.columns:
                merged = merged.join(frame.set_index("case_id")[[column]], how="outer")
                columns.append(column)
    return merged, columns


def paired(a: pd.DataFrame, b: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    from scipy import stats

    rows = []
    for column in columns:
        if column not in a.columns or column not in b.columns:
            continue
        pair = pd.concat([a[column], b[column]], axis=1, keys=["a", "b"]).dropna()
        if len(pair) < 5:
            continue
        diff = pair["a"] - pair["b"]
        try:
            p_value = float(stats.wilcoxon(pair["a"], pair["b"]).pvalue)
        except ValueError:
            p_value = float("nan")
        lower = column in LOWER_BETTER
        better = int(((diff < 0) if lower else (diff > 0)).sum())
        rows.append({
            "metric": column, "a_mean": pair["a"].mean(), "b_mean": pair["b"].mean(),
            "diff": diff.mean(), "rel_pct": diff.mean() / abs(pair["b"].mean()) * 100 if pair["b"].mean() else np.nan,
            "a_better": better, "n": len(pair), "p": p_value,
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default=None, help="对比基线，默认自动选 PSNR 最高的外部方法")
    args = parser.parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    data: dict[str, pd.DataFrame] = {}
    cols: dict[str, list[str]] = {}
    for variant in ["lr", *VARIANTS["compare"], *VARIANTS["ablation"]]:
        frame, columns = load_variant(variant)
        if frame is not None:
            data[variant] = frame
            cols[variant] = columns
    if not data:
        raise SystemExit(f"没有找到任何指标文件，请检查 {METRICS_DIR}")

    order = [v for v in ["lr", *VARIANTS["compare"], *VARIANTS["ablation"]] if v in data]
    all_cols = [c for c in [*STD, *FID, *EXTRA, "lpips"] if any(c in cols[v] for v in data)]

    means = pd.DataFrame({v: data[v][[c for c in all_cols if c in data[v].columns]].mean()
                          for v in order}).T
    means.index.name = "variant"
    means = means.rename(index=VARIANTS["paper_names"])
    means.to_csv(REPORT_DIR / "comparison_test.csv", encoding="utf-8")

    print("=== 对比实验（127 例均值）===")
    print(means.round(4).to_string())

    # 消融表
    ablation = [v for v in VARIANTS["ablation"] if v in data]
    if ablation:
        abl = means.loc[[VARIANTS["paper_names"][v] for v in ablation]]
        abl.to_csv(REPORT_DIR / "ablation_test.csv", encoding="utf-8")
        print("\n=== 消融实验 ===")
        print(abl.round(4).to_string())
    else:
        abl = None

    # 配对：消融各变体 vs concat
    if "concat" in data:
        for variant in [v for v in ablation if v != "concat"]:
            table = paired(data[variant], data["concat"], all_cols)
            table.to_csv(REPORT_DIR / f"paired_{variant}_vs_concat.csv", index=False)
            print(f"\n=== {VARIANTS['paper_names'][variant]} vs concat ===")
            print(table.round(4).to_string(index=False))

    # 配对：主方法 vs 最强外部基线
    candidates = [v for v in VARIANTS["compare"] if v in data]
    baseline = args.baseline
    if baseline is None and candidates:
        baseline = max(candidates, key=lambda v: data[v]["psnr_whole"].mean() if "psnr_whole" in data[v] else 0)
    if baseline and VARIANTS["ours"] in data:
        table = paired(data[VARIANTS["ours"]], data[baseline], all_cols)
        table.to_csv(REPORT_DIR / f"paired_ours_vs_{baseline}.csv", index=False)
        print(f"\n=== 主方法 vs {VARIANTS['paper_names'].get(baseline, baseline)} ===")
        print(table.round(4).to_string(index=False))

    # 中文报告
    lines = ["# CMRG 实验结果汇总（自动生成）", "",
             f"- 数据划分：1001 / 125 / 125（患者级，test = 125 例）",
             f"- 指标目录：`{METRICS_DIR}`", "",
             "## 对比实验（127 例均值）", "",
             "| 方法 | " + " | ".join(NAMES.get(c, c) for c in means.columns) + " |",
             "|---" * (len(means.columns) + 1) + "|"]
    for variant, row in means.iterrows():
        lines.append("| " + str(variant) + " | " + " | ".join(f"{row[c]:.4f}" for c in means.columns) + " |")
    if abl is not None:
        lines += ["", "## 消融实验", "",
                  "| 变体 | " + " | ".join(NAMES.get(c, c) for c in abl.columns) + " |",
                  "|---" * (len(abl.columns) + 1) + "|"]
        for variant, row in abl.iterrows():
            lines.append("| " + str(variant) + " | " + " | ".join(f"{row[c]:.4f}" for c in abl.columns) + " |")
    (REPORT_DIR / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n[report done] -> {REPORT_DIR}")


if __name__ == "__main__":
    main()
