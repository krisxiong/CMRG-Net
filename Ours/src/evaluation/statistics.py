"""Statistical summaries and paired significance testing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.utils.io import ensure_dir


def summarize_series(values: pd.Series) -> dict[str, float | None]:
    array = values.to_numpy(dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"mean": None, "std": None, "ci95_low": None, "ci95_high": None}
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    margin = 1.96 * std / max(np.sqrt(array.size), 1.0)
    return {
        "mean": mean,
        "std": std,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
    }


def summarize_dataframe(df: pd.DataFrame) -> dict[str, dict[str, float | None]]:
    """Summarize all numeric columns in a dataframe."""

    summary = {}
    for column in df.columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            summary[column] = summarize_series(df[column])
    return summary


def paired_wilcoxon_test(reference: pd.Series, candidate: pd.Series) -> dict[str, float]:
    """Compute a paired Wilcoxon signed-rank test."""

    statistic, p_value = wilcoxon(reference.to_numpy(dtype=float), candidate.to_numpy(dtype=float))
    return {"statistic": float(statistic), "p_value": float(p_value)}


def save_statistics(summary: dict, path: str | Path) -> None:
    """Persist summary statistics to JSON."""

    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
