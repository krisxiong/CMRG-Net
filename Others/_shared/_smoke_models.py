"""Forward/backward smoke test for the six baseline adapters (temporary)."""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from methods.registry import METHODS, build_model

PATCH = 128
names = sys.argv[1:] or list(METHODS)

for method in names:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        t0 = time.time()
        model = build_model(method, patch_size=PATCH).cuda()
        build_time = time.time() - t0
        n_params = sum(p.numel() for p in model.parameters())
        lr = torch.randn(1, 1, PATCH, PATCH, device="cuda") * 0.5
        ref = torch.randn(1, 1, PATCH, PATCH, device="cuda") * 0.5
        out = model(lr, ref)
        assert out.shape == lr.shape, f"{method}: {out.shape} != {lr.shape}"
        target = torch.randn_like(out)
        loss = (out - target).abs().mean()
        loss.backward()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        print(f"[OK] {method:7s} params={n_params/1e6:8.3f}M build={build_time:5.2f}s "
              f"peak={peak:5.2f}GB out={tuple(out.shape)}")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] {method}: {type(exc).__name__}: {exc}")
        traceback.print_exc()
