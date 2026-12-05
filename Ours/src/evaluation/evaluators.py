"""High-level evaluator for Work1 reconstruction image metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation.image_metrics import build_lpips_model_from_config, compute_image_metrics
from src.evaluation.statistics import save_statistics, summarize_dataframe


class ImageEvaluator:
    """Compute image metrics and export case-wise results."""

    def __init__(self, config: dict[str, Any], output_dir: str | Path):
        self.config = config
        self.output_dir = Path(output_dir)
        self.lpips_model = build_lpips_model_from_config(config)
        self.foreground_threshold = float(config.get("training", {}).get("losses", {}).get("foreground_threshold", 1e-6))

    def evaluate_case(self, case_id: str, pred, target, seg_mask=None, valid_mask=None) -> dict[str, Any]:
        metrics = compute_image_metrics(
            pred=pred,
            target=target,
            seg_mask=seg_mask,
            valid_mask=valid_mask,
            lpips_model=self.lpips_model,
            foreground_threshold=self.foreground_threshold,
        )
        metrics["case_id"] = case_id
        return metrics

    def export(self, rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
        df = pd.DataFrame(rows)
        df.to_csv(self.output_dir / "per_case_metrics.csv", index=False)
        df.mean(numeric_only=True).to_frame(name="mean").T.to_csv(self.output_dir / "image_metrics.csv", index=False)
        summary = summarize_dataframe(df.select_dtypes(include=["number"]))
        save_statistics(summary, self.output_dir / "statistics.json")
        return summary
