"""Coronal-plane dataset feeding the 2D external SR baselines.

Every external baseline in the V0.3 plan is a natively 2D network, while the
task degrades the volume along the through-plane (Z) axis.  Section 2.3 of the
plan therefore requires fixing one native input direction that *contains* the
Z axis.  We fix the **coronal** plane (a DHW volume sliced as ``vol[:, y, :]``,
i.e. ``D x W``), which keeps the Z axis inside the 2D receptive field.

Losses and metrics are computed on the same plane, so every method sees the
identical observation for a given case / plane / epoch.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .protocol import (
    CLINICAL_PROFILE,
    EVAL_LEVEL,
    SPLIT_CSV,
    build_curriculum,
    build_degrader,
    prepare_case,
    stable_seed,
)


def load_split(split: str, split_csv: str | Path = SPLIT_CSV) -> list[str]:
    table = pd.read_csv(split_csv)
    return sorted(table.loc[table["split"] == split, "case_id"].astype(str).tolist())


class CoronalPlaneDataset(Dataset):
    """Yield ``(LR-target, HR-reference, HR-target)`` coronal patches."""

    def __init__(
        self,
        cases: list[str],
        patch_size: int = 128,
        training: bool = True,
        fixed_level: str = EVAL_LEVEL,
        val_planes: tuple[int, ...] = (95, 120, 145),
        samples_per_case: int = 1,
        augment: bool = True,
        seed: int = 42,
        eval_tag: str = "others_eval_v1",
    ):
        self.cases = list(cases)
        self.patch_size = int(patch_size)
        self.training = bool(training)
        self.val_planes = tuple(int(p) for p in val_planes)
        self.samples_per_case = int(samples_per_case)
        self.augment = bool(augment) and bool(training)
        self.seed = int(seed)
        self.eval_tag = str(eval_tag)
        self.degrader = build_degrader()
        self.curriculum = build_curriculum()
        self.fixed_level = fixed_level
        if fixed_level not in CLINICAL_PROFILE["levels"]:
            raise ValueError(f"Unknown degradation level {fixed_level!r}")
        self.epoch = 0

    # ------------------------------------------------------------------ utils
    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.curriculum.set_epoch(int(epoch))

    def __len__(self) -> int:
        return len(self.cases) * self.samples_per_case

    def _level(self) -> str:
        return self.curriculum.sample_level() if self.training else self.fixed_level

    def _patch(self, plane: np.ndarray, rng: random.Random, *, center: bool) -> tuple[int, int]:
        depth, width = plane.shape
        size = self.patch_size
        depth = max(depth, size)
        width = max(width, size)
        if center:
            start_d = (depth - size) // 2
            start_w = (width - size) // 2
        else:
            start_d = rng.randint(0, depth - size)
            start_w = rng.randint(0, width - size)
        return start_d, start_w

    # -------------------------------------------------------------- main entry
    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = random.Random((self.seed + 1) * 1_000_003 + index * 7919 + self.epoch * 104_729)
        case_id = self.cases[index // self.samples_per_case]
        level = self._level()

        # Evaluation uses one deterministic observation per (case, level) so that
        # every baseline is scored on the identical degraded input.
        seed = None if self.training else stable_seed(case_id, level, self.eval_tag)
        target_hr, reference_hr, lr_interp, support = prepare_case(
            case_id, self.degrader, level, seed=seed
        )

        if self.training:
            plane_index = rng.randint(0, target_hr.shape[1] - 1)
            center = False
        else:
            plane_index = self.val_planes[index % len(self.val_planes)]
            center = True

        start_d, start_w = self._patch(lr_interp[:, plane_index, :], rng, center=center)

        def cut(volume: np.ndarray) -> np.ndarray:
            plane = volume[:, plane_index, :]
            size = self.patch_size
            padded = np.pad(
                plane,
                ((0, max(0, size - plane.shape[0])), (0, max(0, size - plane.shape[1]))),
                mode="edge",
            )
            patch = padded[start_d:start_d + size, start_w:start_w + size]
            return np.array(patch, dtype=np.float32, copy=True)

        hr = cut(target_hr)
        ref = cut(reference_hr)
        lr = cut(lr_interp)
        mask = cut(support.astype(np.float32))

        if self.augment:
            if rng.random() < 0.5:
                hr, ref, lr, mask = (np.ascontiguousarray(a[:, ::-1]) for a in (hr, ref, lr, mask))
            if rng.random() < 0.5:
                hr, ref, lr, mask = (np.ascontiguousarray(a[::-1, :]) for a in (hr, ref, lr, mask))

        to_tensor = lambda a: torch.from_numpy(a).float().unsqueeze(0)
        return {
            "case_id": case_id,
            "plane_index": int(plane_index),
            "crop": (int(start_d), int(start_w), self.patch_size),
            "level": level,
            "lr": to_tensor(lr),
            "ref": to_tensor(ref),
            "hr": to_tensor(hr),
            "mask": to_tensor(mask),
        }


def build_datasets(
    split: str,
    patch_size: int = 128,
    samples_per_case: int = 1,
    val_planes: tuple[int, ...] = (95, 120, 145),
    seed: int = 42,
) -> tuple[CoronalPlaneDataset, CoronalPlaneDataset]:
    """Build ``(train, val)`` plane datasets for one split pair."""

    train_cases = load_split("train")
    val_cases = load_split("val")
    train = CoronalPlaneDataset(
        train_cases,
        patch_size=patch_size,
        training=True,
        samples_per_case=samples_per_case,
        seed=seed,
    )
    val = CoronalPlaneDataset(
        val_cases,
        patch_size=patch_size,
        training=False,
        val_planes=val_planes,
        samples_per_case=len(val_planes),
        seed=seed + 1,
    )
    return train, val
