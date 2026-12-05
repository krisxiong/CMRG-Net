"""Verify that ``addc`` with an identity gate equals plain ``concat``.

Both models are instantiated from the frozen v3 config.  All shared weights are
copied from the concat model, the concat 1x1x1 projection is split into
``W_T`` / ``W_R`` / ``b``, and the two forward passes are compared voxel-wise.

Usage:
    python verify_addc_equivalence.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
WORK1 = PROJECT_ROOT.parent / "Ours"
sys.path.insert(0, str(WORK1))

from src.models.cmrg import build_model  # noqa: E402
from src.utils.config import apply_overrides, load_config  # noqa: E402

CONFIG_PATH = WORK1 / "configs" / "phase2_mask_preservation_v3.yaml"


def build(fusion_type: str):
    config = apply_overrides(
        load_config(CONFIG_PATH),
        [
            f"model.fusion_type={fusion_type}",
            "model.use_reference=True",
        ],
    )
    return build_model(config), config


def main() -> None:
    torch.manual_seed(0)
    concat_model, _ = build("concat")
    addc_model, _ = build("addc")
    concat_model.eval()
    addc_model.eval()

    shared = concat_model.state_dict()
    target = addc_model.state_dict()
    for key, value in target.items():
        if key in shared and shared[key].shape == value.shape:
            value.copy_(shared[key])

    channels = concat_model.channels
    for index, block in enumerate(concat_model.concat_fusion_blocks):
        c = channels[index]
        weight = block.weight.detach()
        target[f"additive_target_proj.{index}.weight"].copy_(weight[:, :c])
        target[f"additive_reference_proj.{index}.weight"].copy_(weight[:, c:])
        target[f"additive_bias.{index}"].copy_(block.bias.detach())
    addc_model.load_state_dict(target)

    lr = torch.randn(1, 1, 112, 112, 112)
    ref = torch.randn(1, 1, 112, 112, 112)
    edge = torch.randn(1, 1, 112, 112, 112)
    meta = torch.zeros(1, 5)

    with torch.no_grad():
        out_concat = concat_model(lr, ref, edge, meta, valid_mask=torch.ones_like(lr))
        out_addc = addc_model(lr, ref, edge, meta, valid_mask=torch.ones_like(lr))

    diff = (out_concat["recon_hr"] - out_addc["recon_hr"]).abs()
    print(f"max_abs_diff = {float(diff.max().item()):.3e}")
    print(f"mean_abs_diff = {float(diff.mean().item()):.3e}")
    print(f"concat params = {sum(p.numel() for p in concat_model.parameters()) / 1e6:.6f} M")
    print(f"addc   params = {sum(p.numel() for p in addc_model.parameters()) / 1e6:.6f} M")
    extra = sum(p.numel() for name, p in addc_model.named_parameters() if name.startswith("additive_channel_gates"))
    print(f"channel-gate params = {extra / 1e6:.6f} M")

    if float(diff.max().item()) > 1e-5:
        raise SystemExit("Equivalence check FAILED")
    print("Equivalence check PASSED")


if __name__ == "__main__":
    main()
