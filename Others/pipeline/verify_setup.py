"""最终校验：配置可加载、四种融合可构建、课程阈值正确、pipeline 可导入。

    python pipeline/verify_setup.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

OTHERS = Path(__file__).resolve().parents[1]
PROJECT_ROOT = OTHERS.parent
WORK1 = PROJECT_ROOT / "Ours"
sys.path.insert(0, str(WORK1))

from src.models.cmrg import build_model  # noqa: E402
from src.utils.config import apply_overrides, load_config  # noqa: E402

CONFIG = WORK1 / "configs" / "phase2_mask_preservation_v3.yaml"


def main() -> None:
    base = load_config(CONFIG)
    train = base["training"]
    print(f"epochs            = {train['epochs']}")
    print(f"clinical levels   = {train['degradation']['clinical_profile']['active_levels']}")
    print(f"clinical thresh   = {train['degradation']['clinical_profile']['epoch_thresholds']}")

    for fusion in ("addcs", "addc", "concat", "target_only"):
        overrides = [
            f"model.fusion_type={fusion}",
            "model.use_reference=" + ("False" if fusion == "target_only" else "True"),
        ]
        model = build_model(apply_overrides(load_config(CONFIG), overrides)).eval()
        with torch.no_grad():
            out = model(
                torch.randn(1, 1, 32, 32, 32),
                torch.randn(1, 1, 32, 32, 32),
                torch.randn(1, 1, 32, 32, 32),
                torch.zeros(1, 5),
            )
        print(f"{fusion:12s} params={sum(p.numel() for p in model.parameters()) / 1e6:.4f}M "
              f"finite={bool(torch.isfinite(out['recon_hr']).all())}")

    for name in ("run_smoke.py", "run_main.py", "run_compare.py", "run_ablation.py",
                 "run_downstream.py", "run_radiomics.py", "run_report.py"):
        result = subprocess.run([sys.executable, name, "--help"],
                                cwd=str(OTHERS / "pipeline"), capture_output=True, text=True)
        print(f"{'OK  ' if result.returncode == 0 else 'FAIL'} pipeline/{name}")


if __name__ == "__main__":
    main()
