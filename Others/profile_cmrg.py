"""Params / FLOPs for concat, addc (channel gate), addcs (CMCS) at the native 112^3 ROI.

FLOPs are counted with ``torch.utils.flop_counter.FlopCounterMode``; latency is
intentionally not measured here (the GPU is shared with another job).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

PROJECT_ROOT = Path(__file__).resolve().parent
WORK1 = PROJECT_ROOT.parent / "Ours"
sys.path.insert(0, str(WORK1))

from src.models.cmrg import build_model  # noqa: E402
from src.utils.config import apply_overrides, load_config  # noqa: E402

CONFIG_PATH = WORK1 / "configs" / "phase2_mask_preservation_v3.yaml"
ROI = 112
DEAD_PREFIXES = ("concat_fusion_blocks.",)
VARIANTS = {"concat": "concat", "cmcs_c": "addc", "cmcs_cs": "addcs"}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for label, fusion in VARIANTS.items():
        config = apply_overrides(
            load_config(CONFIG_PATH),
            [f"model.fusion_type={fusion}", "model.use_reference=True"],
        )
        model = build_model(config).to(device).eval()

        registered = sum(p.numel() for p in model.parameters())
        dead = sum(p.numel() for name, p in model.named_parameters() if name.startswith(DEAD_PREFIXES))
        executed = registered - dead

        lr = torch.randn(1, 1, ROI, ROI, ROI, device=device)
        ref = torch.randn(1, 1, ROI, ROI, ROI, device=device)
        meta = torch.zeros(1, 5, device=device)
        with torch.no_grad():
            model(lr, ref, ref, meta)
            with FlopCounterMode(display=False) as counter:
                model(lr, ref, ref, meta)
        flops = counter.get_total_flops()

        rows.append(
            {
                "variant": label,
                "params_registered_m": registered / 1e6,
                "params_executed_m": executed / 1e6,
                "size_fp32_mb": executed * 4 / 1024 ** 2,
                "gflops_112roi": flops / 1e9,
                "gflops_per_mvoxel": flops / 1e9 / (ROI ** 3 / 1e6),
            }
        )
        print(f"{label:10s} exec={executed/1e6:.4f}M GFLOPs={flops/1e9:.2f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    out = PROJECT_ROOT / "runs" / "cmrg_complexity.csv"
    table.to_csv(out, index=False)
    print(table.round(4).to_string(index=False))
    print(f"written -> {out}")


if __name__ == "__main__":
    main()
