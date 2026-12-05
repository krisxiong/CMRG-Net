"""Shared training loop infrastructure for all experiment phases."""

from __future__ import annotations

import os
import sys
import time
import random
import shutil
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.brats_dataset import BraTSDataset
from src.data.collate import CaseBatchCollator, PatchBatchCollator
from src.evaluation.evaluators import ImageEvaluator
from src.evaluation.inference import forward_reconstruction_model, resolve_inference_mode, run_sliding_window_reconstruction
from src.models.cmrg import build_model
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config import build_timestamp, compute_config_hash
from src.utils.io import ensure_dir, get_git_info, save_json, save_yaml, write_text
from src.utils.logger import CSVLogger, ExperimentLogger
from src.utils.mixed_precision import autocast_context, build_grad_scaler
from src.utils.seed import set_seed
from src.visualization.case_layout import prepare_case_layout, view_output_path, volume_output_path
from src.visualization.confidence_vis import save_confidence_artifacts
from src.visualization.figure_builder import save_case_comparison_panel
from src.visualization.gate_vis import gate_artifact_paths, resolve_gate_output_dir, save_gate_artifacts
from src.visualization.save_nifti import save_nifti
from src.visualization.save_png import save_center_slice_png, save_three_view_png


DATASET_MAP = {
    "brats_adult": BraTSDataset,
}


class BaseTrainer:
    """Reusable trainer base class with experiment management."""

    def __init__(
        self,
        config: dict[str, Any],
        output_root_override: str | None = None,
        resume_checkpoint: str | None = None,
        resume_output_dir: str | None = None,
    ):
        self.config = config
        self.resume_checkpoint = resume_checkpoint
        self.resume_output_dir = Path(resume_output_dir).resolve() if resume_output_dir else None
        set_seed(int(config["seed"]), cudnn_benchmark=bool(config["runtime"].get("cudnn_benchmark", False)))
        self.device = self._resolve_device(config["runtime"].get("device", "cuda"))
        self.output_dir = self._build_output_dir(output_root_override)
        self.ckpt_dir = ensure_dir(self.output_dir / "checkpoints")
        self.vis_dir = ensure_dir(self.output_dir / "visualizations")
        self.metrics_dir = ensure_dir(self.output_dir / "metrics")
        self.logger = ExperimentLogger(self.output_dir, backend=config.get("logging", {}).get("backend", "tensorboard"))
        self.degradation_logger = CSVLogger(self.output_dir / "degradation_log.csv")
        self.nonfinite_logger = CSVLogger(self.output_dir / "nonfinite_steps.csv")
        self.val_case_logger = CSVLogger(self.output_dir / "val_case_log.csv")
        self.metrics_val_case_logger = CSVLogger(self.metrics_dir / "val_case_log.csv")
        self.training_epoch_logger = CSVLogger(self.output_dir / "training_log.csv")
        self.summary_metrics_logger = CSVLogger(self.metrics_dir / "summary_metrics.csv")
        self.visualization_index_logger = CSVLogger(self.vis_dir / "visualization_index.csv")
        self.best_checkpoint_payload: dict[str, Any] = {}
        self.latest_val_aggregate: dict[str, Any] = {}
        self._save_run_context()

        self.model = build_model(config).to(self.device)
        self._load_pretrained_model_weights()
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=float(config["training"]["lr"]),
            weight_decay=float(config["training"].get("weight_decay", 0.0)),
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, int(config["training"]["epochs"])),
            eta_min=float(config["training"].get("scheduler", {}).get("min_lr", 1e-6)),
        )
        self.amp_enabled = bool(config["runtime"].get("amp", True)) and self.device.type == "cuda"
        self.amp_dtype = str(config["runtime"].get("amp_dtype", "float16"))
        self.scaler = build_grad_scaler(
            self.amp_enabled,
            init_scale=float(config["runtime"].get("amp_init_scale", 1024.0)),
            dtype=self.amp_dtype,
        )
        self.train_loader, self.val_loader = self._build_dataloaders()
        self.data_manifest = self._save_data_manifest()
        self._save_experiment_manifest()
        self._save_batch_sanity_log()
        self.image_evaluator = ImageEvaluator(config=config, output_dir=self.output_dir)
        self.global_step = 0
        self.start_epoch = 1
        if self.resume_checkpoint:
            self._restore_from_checkpoint(self.resume_checkpoint)

    def _resolve_device(self, requested: str) -> torch.device:
        if requested == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _resolve_output_root(self, output_root_override: str | None) -> Path:
        """Resolve and guard the experiment output root."""

        raw_root = Path(output_root_override or self.config["output"]["root"])
        project_root = Path.cwd().resolve()
        output_root = raw_root if raw_root.is_absolute() else project_root / raw_root
        output_root = output_root.resolve()
        if output_root == project_root:
            raise ValueError("Refusing to write experiment outputs directly into the project root.")
        if output_root.parent == project_root and output_root.name.lower().startswith("runs"):
            raise ValueError(
                "Refusing root-level runs_* output directory. Use experiments/work1/<group> or set output.root."
            )
        return output_root

    def _build_output_dir(self, output_root_override: str | None) -> Path:
        if self.resume_output_dir is not None:
            ensure_dir(self.resume_output_dir)
            return self.resume_output_dir
        output_root = self._resolve_output_root(output_root_override)
        exp_name = self.config["experiment"]["name"]
        timestamp = build_timestamp()
        candidate = output_root / exp_name / timestamp
        if candidate.exists() and not self.config["output"].get("overwrite", False):
            raise FileExistsError(f"Output directory already exists: {candidate}")
        ensure_dir(candidate)
        return candidate

    def _save_run_context(self) -> None:
        save_yaml(self.config, self.output_dir / "full_config.yaml")
        write_text(" ".join(sys.argv), self.output_dir / "command.txt")
        write_text(get_git_info(Path.cwd()), self.output_dir / "git_info.txt")

    def _load_pretrained_model_weights(self) -> None:
        """Optionally initialize model weights from a checkpoint without restoring optimizer state."""

        checkpoint_path = self.config.get("training", {}).get("pretrained_model_checkpoint", "")
        if not checkpoint_path:
            return
        payload = load_checkpoint(checkpoint_path, map_location=self.device)
        state_dict = payload.get("model", payload)
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing:
            write_text("\n".join(map(str, missing)), self.output_dir / "pretrained_missing_keys.txt")
        if unexpected:
            write_text("\n".join(map(str, unexpected)), self.output_dir / "pretrained_unexpected_keys.txt")

    def _restore_from_checkpoint(self, checkpoint_path: str) -> None:
        """Restore training state from a checkpoint."""

        payload = load_checkpoint(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(payload["model"])
        if "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        if "scheduler" in payload:
            self.scheduler.load_state_dict(payload["scheduler"])
        self.global_step = int(payload.get("global_step", 0))
        self.start_epoch = int(payload.get("epoch", 0)) + 1

    def _build_dataloaders(self) -> tuple[DataLoader, DataLoader | None]:
        dataset_name = self.config["data"]["dataset_name"]
        dataset_cls = DATASET_MAP.get(dataset_name)
        if dataset_cls is None:
            raise ValueError(f"Unsupported dataset name: {dataset_name}")
        train_collate_fn = PatchBatchCollator(
            patch_size=tuple(self.config["data"]["patch_size"]),
            lesion_ratio=float(self.config["data"].get("lesion_sampling_ratio", 0.5)),
        )
        val_collate_fn = CaseBatchCollator()
        runtime_cfg = self.config.get("runtime", {})
        num_workers = int(runtime_cfg.get("num_workers", 0))
        loader_kwargs: dict[str, Any] = {
            "num_workers": num_workers,
            "pin_memory": bool(runtime_cfg.get("pin_memory", True)) and self.device.type == "cuda",
        }
        if num_workers > 0:
            loader_kwargs["persistent_workers"] = bool(runtime_cfg.get("persistent_workers", True))
            loader_kwargs["prefetch_factor"] = int(runtime_cfg.get("prefetch_factor", 2))
        train_dataset = dataset_cls(self.config, split="train", training=True)
        train_loader = DataLoader(
            train_dataset,
            batch_size=int(self.config["training"]["batch_size"]),
            shuffle=True,
            collate_fn=train_collate_fn,
            **loader_kwargs,
        )
        val_dataset = dataset_cls(self.config, split="val", training=False)
        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=val_collate_fn,
            **loader_kwargs,
        )
        return train_loader, val_loader

    @staticmethod
    def _dataset_records(loader: DataLoader | None) -> list[dict[str, Any]]:
        dataset = getattr(loader, "dataset", None)
        records = getattr(dataset, "records", []) if dataset is not None else []
        return list(records or [])

    @staticmethod
    def _record_case_ids(records: list[dict[str, Any]]) -> list[str]:
        return [str(record.get("case_id")) for record in records]

    @staticmethod
    def _write_case_list(case_ids: list[str], path: Path) -> str:
        write_text("\n".join(case_ids) + ("\n" if case_ids else ""), path)
        return str(path)

    def _read_metadata_dataframe(self) -> pd.DataFrame | None:
        data_cfg = self.config.get("data", {})
        if bool(data_cfg.get("toy", {}).get("enabled", False)):
            return None
        metadata_path = Path(data_cfg.get("metadata_csv", ""))
        if not metadata_path.exists():
            return None
        return pd.read_csv(metadata_path)

    def _read_split_dataframe(self) -> pd.DataFrame | None:
        split_file = self.config.get("data", {}).get("split_file")
        if not split_file:
            return None
        split_path = Path(split_file)
        if not split_path.exists():
            return None
        split_df = pd.read_csv(split_path)
        required = {"case_id", "split"}
        missing = required.difference(split_df.columns)
        if missing:
            raise ValueError(f"Split file {split_path} is missing required columns: {sorted(missing)}")
        return split_df

    @staticmethod
    def _case_summaries(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        summaries = []
        for record in records:
            summaries.append(
                {
                    "case_id": str(record.get("case_id")),
                    "available_modalities": list(record.get("available_modalities", [])),
                    "target_modality": str(record.get("target_row", {}).get("modality", "")),
                    "reference_modality": str(record.get("reference_row", {}).get("modality", "")),
                }
            )
        return summaries

    @staticmethod
    def _assert_no_split_overlap(split_cases: dict[str, list[str]]) -> None:
        splits = sorted(split_cases)
        for left_index, left_name in enumerate(splits):
            left = set(split_cases[left_name])
            for right_name in splits[left_index + 1 :]:
                overlap = sorted(left.intersection(split_cases[right_name]))
                if overlap:
                    raise RuntimeError(
                        f"Case split leakage detected between {left_name} and {right_name}: {overlap[:10]}"
                    )

    def _validate_metadata_and_split(
        self,
        metadata_df: pd.DataFrame | None,
        split_df: pd.DataFrame | None,
        train_cases: list[str],
        val_cases: list[str],
        test_cases: list[str],
    ) -> None:
        if split_df is not None and metadata_df is not None:
            metadata_cases = set(metadata_df["case_id"].astype(str))
            split_cases = set(split_df["case_id"].astype(str))
            missing = sorted(split_cases.difference(metadata_cases))
            if missing:
                raise RuntimeError(f"Split file contains cases missing from metadata_csv: {missing[:10]}")
        if metadata_df is None:
            return
        data_cfg = self.config.get("data", {})
        target_modality = str(data_cfg.get("target_modality", ""))
        reference_modality = str(data_cfg.get("reference_primary_modality", data_cfg.get("reference_modality", "")))
        reference_source = str(data_cfg.get("reference_source", "configured_reference"))
        required = {target_modality}
        if reference_source != "same_target":
            required.add(reference_modality)
        used_cases = sorted(set(train_cases + val_cases + test_cases))
        grouped = {
            str(case_id): set(group["modality"].astype(str))
            for case_id, group in metadata_df.groupby("case_id")
        }
        missing_cases = [case_id for case_id in used_cases if case_id not in grouped]
        if missing_cases:
            raise RuntimeError(f"Experiment cases missing from metadata_csv: {missing_cases[:10]}")
        missing_modalities = {
            case_id: sorted(required.difference(grouped[case_id]))
            for case_id in used_cases
            if required.difference(grouped[case_id])
        }
        if missing_modalities:
            examples = dict(list(missing_modalities.items())[:10])
            raise RuntimeError(
                f"Experiment cases are missing required modalities {sorted(required)} in metadata_csv: {examples}"
            )

    def _save_data_manifest(self) -> dict[str, Any]:
        train_records = self._dataset_records(self.train_loader)
        val_records = self._dataset_records(self.val_loader)
        train_cases = self._record_case_ids(train_records)
        val_cases = self._record_case_ids(val_records)
        split_df = self._read_split_dataframe()
        metadata_df = self._read_metadata_dataframe()
        test_cases: list[str] = []
        if split_df is not None:
            split_groups = {
                str(split_name): sorted(group["case_id"].astype(str).unique().tolist())
                for split_name, group in split_df.groupby("split")
            }
            test_cases = split_groups.get("test", [])
            self._assert_no_split_overlap(split_groups)
        else:
            split_groups = {}
        self._assert_no_split_overlap({"train": train_cases, "val": val_cases, "test": test_cases})
        self._validate_metadata_and_split(metadata_df, split_df, train_cases, val_cases, test_cases)

        train_cases_path = self._write_case_list(train_cases, self.output_dir / "train_cases.txt")
        val_cases_path = self._write_case_list(val_cases, self.output_dir / "val_cases.txt")
        test_cases_path = self._write_case_list(test_cases, self.output_dir / "test_cases.txt") if test_cases else None
        data_cfg = self.config.get("data", {})
        manifest = {
            "target_modality": data_cfg.get("target_modality"),
            "reference_primary_modality": data_cfg.get("reference_primary_modality", data_cfg.get("reference_modality")),
            "aux_reference_modalities": list(data_cfg.get("aux_reference_modalities", []) or []),
            "reference_source": data_cfg.get("reference_source"),
            "metadata_csv": data_cfg.get("metadata_csv"),
            "split_file": data_cfg.get("split_file"),
            "metadata_stats_path": data_cfg.get("metadata_stats_path"),
            "num_train_cases": len(train_cases),
            "num_val_cases": len(val_cases),
            "num_test_cases": len(test_cases),
            "train_cases_path": train_cases_path,
            "val_cases_path": val_cases_path,
            "test_cases_path": test_cases_path,
            "train_cases": train_cases,
            "val_cases": val_cases,
            "test_cases": test_cases,
            "train_case_summaries": self._case_summaries(train_records),
            "val_case_summaries": self._case_summaries(val_records),
            "split_file_cases": split_groups,
        }
        save_json(manifest, self.output_dir / "data_manifest.json")
        return manifest

    def _save_experiment_manifest(self) -> None:
        data_cfg = self.config.get("data", {})
        model_cfg = self.config.get("model", {})
        training_cfg = self.config.get("training", {})
        cache_cfg = data_cfg.get("disk_cache", {}) or {}
        train_dataset = getattr(self.train_loader, "dataset", None)
        config_hash = self.config.get("_config_hash") or compute_config_hash(self.config)
        manifest = {
            "experiment_name": self.config.get("experiment", {}).get("name"),
            "timestamp": self.output_dir.name,
            "config_path": self.config.get("_config_path"),
            "config_overrides": self.config.get("_config_overrides", []),
            "resolved_config_path": str(self.output_dir / "full_config.yaml"),
            "seed": self.config.get("seed"),
            "target_modality": data_cfg.get("target_modality"),
            "reference_primary_modality": data_cfg.get("reference_primary_modality", data_cfg.get("reference_modality")),
            "aux_reference_modalities": list(data_cfg.get("aux_reference_modalities", []) or []),
            "metadata_csv": data_cfg.get("metadata_csv"),
            "split_file": data_cfg.get("split_file"),
            "metadata_stats_path": data_cfg.get("metadata_stats_path"),
            "cache": {
                "enabled": bool(cache_cfg.get("enabled", False)),
                "mode": self._cache_sanity_summary().get("mode"),
                "cache_path": str(getattr(train_dataset, "disk_cache_root", "")) if bool(cache_cfg.get("enabled", False)) else None,
                "cache_version": data_cfg.get("cache_version", "work1_v2"),
                "config_hash": config_hash,
                "regenerate_cache": bool(data_cfg.get("regenerate_cache", False)),
                "validate_cache_manifest": bool(data_cfg.get("validate_cache_manifest", True)),
            },
            "data": {
                "num_train_cases": self.data_manifest.get("num_train_cases", 0),
                "num_val_cases": self.data_manifest.get("num_val_cases", 0),
                "num_test_cases": self.data_manifest.get("num_test_cases", 0),
                "train_cases_path": self.data_manifest.get("train_cases_path"),
                "val_cases_path": self.data_manifest.get("val_cases_path"),
                "test_cases_path": self.data_manifest.get("test_cases_path"),
            },
            "model": {
                "name": model_cfg.get("name"),
                "base_channels": model_cfg.get("base_channels"),
                "fusion_type": model_cfg.get("fusion_type", "addcs"),
                "use_reference": bool(model_cfg.get("use_reference", data_cfg.get("use_reference", True))),
                "use_metadata_film": bool(model_cfg.get("metadata_dim", 0)),
                "use_metadata_film_flag": bool(model_cfg.get("use_metadata_film", True)),
                "metadata_film_enabled": bool(model_cfg.get("use_metadata_film", True)),
            },
            "training": {
                "epochs": training_cfg.get("epochs"),
                "batch_size": training_cfg.get("batch_size"),
                "optimizer": training_cfg.get("optimizer"),
                "scheduler": training_cfg.get("scheduler", {}).get("name"),
            },
            "outputs": {
                "checkpoint_dir": str(self.ckpt_dir),
                "metrics_dir": str(self.metrics_dir),
                "visualization_dir": str(self.vis_dir),
                "per_case_metrics": str(self.output_dir / "per_case_metrics.csv"),
                "image_metrics": str(self.output_dir / "image_metrics.csv"),
                "val_case_log": str(self.output_dir / "val_case_log.csv"),
            },
            "checkpoint": {
                "formal_monitor": "fullval_ssim",
                "mode": "max",
                "formal_checkpoint": str(self.ckpt_dir / "best_fullval_ssim.ckpt"),
                "legacy_selector_metric_weights": training_cfg.get("selector", {}).get("metric_weights", {}),
                "legacy_selector_checkpoint": str(self.ckpt_dir / "best_val.ckpt"),
                "legacy_loss_checkpoint": str(self.ckpt_dir / "best_loss.ckpt"),
            },
            "metric_protocol": {
                "formal_metric_level": self._validation_metric_level(),
                "formal_inference_mode": self._inference_mode(),
                "formal_target": "target_hr",
                "formal_prediction": "recon_hr",
            },
        }
        save_json(manifest, self.output_dir / "experiment_manifest.json")

    @staticmethod
    def _first_batch_value(value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return value[0] if value else None
        return value

    @staticmethod
    def _tensor_sanity_summary(value: Any, warnings: list[str], key: str, *, include_nonzero: bool = False) -> dict[str, Any] | None:
        if value is None:
            warnings.append(f"{key} is missing or None.")
            return None
        if not isinstance(value, torch.Tensor):
            warnings.append(f"{key} is not a tensor: {type(value).__name__}.")
            return None
        detached = value.detach()
        summary: dict[str, Any] = {
            "shape": list(detached.shape),
            "dtype": str(detached.dtype),
        }
        if detached.numel() == 0:
            warnings.append(f"{key} is empty.")
            summary.update({"min": None, "max": None, "mean": None})
            if include_nonzero:
                summary["nonzero_ratio"] = None
            return summary
        finite = detached.float().cpu()
        summary.update(
            {
                "min": float(finite.min().item()),
                "max": float(finite.max().item()),
                "mean": float(finite.mean().item()),
            }
        )
        if include_nonzero:
            summary["nonzero_ratio"] = float((finite.abs() > 0).float().mean().item())
        return summary

    def _cache_sanity_summary(self) -> dict[str, Any]:
        dataset = getattr(self.train_loader, "dataset", None)
        if dataset is None:
            return {"mode": None}
        disk_cache_enabled = bool(getattr(dataset, "disk_cache_enabled", False))
        cache_in_memory = bool(getattr(dataset, "cache_in_memory", False))
        use_processed_cache = bool(getattr(dataset, "use_processed_cache", False))
        modes = []
        if use_processed_cache:
            modes.append("processed")
        if cache_in_memory:
            modes.append("memory")
        if disk_cache_enabled:
            modes.append("disk")
        if not modes:
            modes.append("disabled")
        return {
            "mode": "+".join(modes),
            "use_processed_cache": use_processed_cache,
            "cache_in_memory": cache_in_memory,
            "disk_cache_enabled": disk_cache_enabled,
            "disk_cache_root": str(getattr(dataset, "disk_cache_root", "")) if disk_cache_enabled else None,
        }

    def _sample_batch_for_sanity_log(self) -> dict[str, Any]:
        """Build one representative batch while preserving global RNG state."""

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            dataset = self.train_loader.dataset
            batch_size = max(1, int(self.config["training"].get("batch_size", 1)))
            num_samples = min(batch_size, len(dataset))
            samples = [dataset[index] for index in range(num_samples)]
            return self.train_loader.collate_fn(samples)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)

    def _save_batch_sanity_log(self) -> None:
        """Persist a compact first-batch protocol check without changing training RNG."""

        warnings: list[str] = []
        batch = self._sample_batch_for_sanity_log()
        dataset = getattr(self.train_loader, "dataset", None)
        metadata_vector = batch.get("metadata_vector")
        if isinstance(metadata_vector, torch.Tensor):
            metadata_payload: Any = metadata_vector.detach().cpu().tolist()
            metadata_all_zero = bool(torch.all(metadata_vector.detach().cpu() == 0).item())
            if metadata_all_zero:
                warnings.append(
                    "metadata_vector is all zeros; metadata FiLM is not effectively exercised in this smoke run."
                )
        else:
            metadata_payload = None
            metadata_all_zero = None
            warnings.append("metadata_vector is missing or not a tensor.")
        payload = {
            "case_id": self._first_batch_value(batch.get("case_id")),
            "target_modality": self._first_batch_value(batch.get("target_modality")) or getattr(dataset, "target_modality", None),
            "reference_modality": self._first_batch_value(batch.get("reference_primary_modality")) or getattr(dataset, "primary_reference_modality", None),
            "reference_source": self._first_batch_value(batch.get("reference_source")) or getattr(dataset, "reference_source", None),
            "available_modalities": batch.get("available_modalities") or getattr(dataset, "available_modalities", None),
            "aux_reference_modalities": self._first_batch_value(batch.get("aux_reference_modalities")) or getattr(dataset, "aux_reference_modalities", []),
            "target_lr_interp": self._tensor_sanity_summary(batch.get("target_lr_interp"), warnings, "target_lr_interp"),
            "reference_hr": self._tensor_sanity_summary(batch.get("reference_hr"), warnings, "reference_hr"),
            "reference_edge": self._tensor_sanity_summary(batch.get("reference_edge"), warnings, "reference_edge", include_nonzero=True),
            "target_hr": self._tensor_sanity_summary(batch.get("target_hr"), warnings, "target_hr"),
            "seg_mask": self._tensor_sanity_summary(batch.get("seg_mask"), warnings, "seg_mask", include_nonzero=True)
            if batch.get("seg_mask") is not None
            else None,
            "metadata_vector": metadata_payload,
            "metadata_all_zero": metadata_all_zero,
            "valid_mask": self._tensor_sanity_summary(batch.get("valid_mask"), warnings, "valid_mask", include_nonzero=True)
            if batch.get("valid_mask") is not None
            else None,
            "cache": self._cache_sanity_summary(),
            "warnings": warnings,
        }
        save_json(payload, self.output_dir / "batch_sanity.json")

    def _move_value_to_device(self, value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.to(self.device)
        if isinstance(value, dict):
            return {key: self._move_value_to_device(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._move_value_to_device(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._move_value_to_device(item) for item in value)
        return value

    def move_batch_to_device(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Move tensor batch members to the configured device."""

        keep_on_cpu = set(self.config.get("runtime", {}).get("keep_on_cpu_keys", ["target_lr_native"]))
        return {
            key: value if key in keep_on_cpu else self._move_value_to_device(value)
            for key, value in batch.items()
        }

    def compute_loss(self, outputs: dict[str, Any], batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Implemented by phase-specific trainers."""

        raise NotImplementedError

    def _selector_score(self, metrics: dict[str, float]) -> float:
        weights = self.config["training"].get("selector", {}).get("metric_weights", {})
        if not weights:
            return float(metrics.get("ssim", 0.0))
        return float(sum(float(weights.get(key, 0.0)) * float(metrics.get(key, 0.0)) for key in weights))

    def _task_score(self, metrics: dict[str, float]) -> float:
        if "dice_wt" in metrics:
            return float(metrics["dice_wt"])
        return self._selector_score(metrics)

    def _checkpoint_state(self, epoch: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        state = {
            "epoch": epoch,
            "global_step": self.global_step,
            "config": self.config,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
        }
        if extra:
            state.update(extra)
        return state

    def _log_degradation(self, epoch: int, step: int, batch: dict[str, Any]) -> None:
        info = batch["degradation_info"]
        levels = info.get("level", [])
        actual_scales = info.get("actual_scale", [])
        row = {
            "epoch": epoch,
            "step": step,
            "levels": "|".join(map(str, levels)),
            "actual_scales": "|".join(map(str, actual_scales)),
            "slice_thickness_mm": "|".join(map(str, info.get("slice_thickness_mm", []))),
            "slice_spacing_mm": "|".join(map(str, info.get("slice_spacing_mm", []))),
            "slice_gap_mm": "|".join(map(str, info.get("slice_gap_mm", []))),
            "psf_model": "|".join(map(str, info.get("psf_model", []))),
            "native_sampling_mode": "|".join(map(str, info.get("native_sampling_mode", []))),
            "reconstruction_mode": "|".join(map(str, info.get("reconstruction_mode", []))),
            "clinical_level": "|".join(map(str, info.get("clinical_level", []))),
            "rician_sigma": "|".join(map(str, info.get("rician_sigma", []))),
            "inplane_blur_sigma": "|".join(map(str, info.get("inplane_blur_sigma", []))),
            "inplane_scale": "|".join(map(str, info.get("inplane_scale", []))),
            "sanitized_modalities": "|".join(map(str, info.get("sanitized_modalities", []))),
        }
        self.degradation_logger.log(row)

    def _has_nonfinite_gradients(self) -> bool:
        for parameter in self.model.parameters():
            if parameter.grad is None:
                continue
            if not torch.isfinite(parameter.grad).all():
                return True
        return False

    def _should_save_visual_case(self, case_id: str, batch_index: int) -> bool:
        fixed_cases = list(self.config.get("logging", {}).get("fixed_visualization_cases", []))
        if fixed_cases:
            return case_id in fixed_cases
        num_cases = int(self.config.get("visualization", {}).get("num_cases", 2))
        return batch_index < num_cases

    def _max_val_cases(self) -> int | None:
        max_cases = self.config.get("evaluation", {}).get("max_val_cases")
        if max_cases in (None, "", 0, "0"):
            return None
        value = int(max_cases)
        return value if value > 0 else None

    def _patch_validation_cfg(self) -> dict[str, Any]:
        """Return validation-time patch cropping configuration."""

        return dict(self.config.get("evaluation", {}).get("patch_validation", {}) or {})

    def _validation_patch_size(self, spatial_shape: tuple[int, int, int]) -> tuple[int, int, int]:
        cfg = self._patch_validation_cfg()
        raw_size = cfg.get("patch_size") or self.config["data"].get("patch_size", spatial_shape)
        patch_size = tuple(int(value) for value in raw_size)
        return tuple(min(size, dim) for size, dim in zip(patch_size, spatial_shape))

    def _valid_mask_for_item(self, batch: dict[str, Any], item_index: int = 0) -> torch.Tensor:
        """Return the configured valid foreground mask for one batch item."""

        if batch.get("valid_mask") is not None:
            return (batch["valid_mask"][item_index] > 0).float()
        threshold = float(self.config.get("training", {}).get("losses", {}).get("foreground_threshold", 1e-6))
        target = batch["target_hr"][item_index].abs() > threshold
        reference = batch["reference_hr"][item_index].abs() > threshold
        return (target | reference).float()

    def _validation_patch_start(self, batch: dict[str, Any], patch_size: tuple[int, int, int]) -> tuple[int, int, int]:
        """Choose a deterministic validation crop, preferring lesion/foreground center."""

        spatial_shape = tuple(int(dim) for dim in batch["target_hr"].shape[-3:])
        cfg = self._patch_validation_cfg()
        mask = None
        if bool(cfg.get("lesion_centered", True)) and batch.get("seg_mask") is not None:
            lesion = batch["seg_mask"][0, 0] > 0
            if bool(lesion.any()):
                mask = lesion
        if mask is None:
            foreground = self._valid_mask_for_item(batch, 0)[0] > 0
            if bool(foreground.any()):
                mask = foreground
        if mask is not None:
            center = torch.nonzero(mask, as_tuple=False).float().mean(dim=0)
            center_indices = [int(round(float(value))) for value in center]
        else:
            center_indices = [dim // 2 for dim in spatial_shape]
        starts = []
        for center, size, dim in zip(center_indices, patch_size, spatial_shape):
            max_start = max(dim - size, 0)
            starts.append(max(0, min(center - size // 2, max_start)))
        return tuple(starts)

    def _crop_tensor_like_volume(
        self,
        value: torch.Tensor,
        starts: tuple[int, int, int],
        patch_size: tuple[int, int, int],
        source_shape: tuple[int, int, int] | None = None,
    ) -> torch.Tensor:
        """Crop tensors that share the validation HR grid."""

        if value.ndim < 5:
            return value
        spatial_shape = tuple(int(dim) for dim in value.shape[-3:])
        target_shape = tuple(int(dim) for dim in (source_shape if source_shape is not None else spatial_shape))
        if spatial_shape != target_shape:
            return value
        d0, h0, w0 = starts
        pd, ph, pw = patch_size
        return value[..., d0 : d0 + pd, h0 : h0 + ph, w0 : w0 + pw]

    def _crop_validation_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Crop a full validation case to one deterministic patch when requested."""

        cfg = self._patch_validation_cfg()
        if not bool(cfg.get("enabled", False)):
            return batch
        spatial_shape = tuple(int(dim) for dim in batch["target_hr"].shape[-3:])
        patch_size = self._validation_patch_size(spatial_shape)
        starts = self._validation_patch_start(batch, patch_size)
        cropped: dict[str, Any] = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                cropped[key] = self._crop_tensor_like_volume(value, starts, patch_size, source_shape=spatial_shape)
            elif isinstance(value, dict):
                cropped[key] = {
                    item_key: self._crop_tensor_like_volume(item_value, starts, patch_size, source_shape=spatial_shape)
                    if isinstance(item_value, torch.Tensor)
                    else item_value
                    for item_key, item_value in value.items()
                }
            else:
                cropped[key] = value
        cropped["validation_patch_start"] = starts
        cropped["validation_patch_size"] = patch_size
        return cropped

    def _inference_mode(self) -> str:
        """Resolve the configured validation/test inference mode."""

        return resolve_inference_mode(self.config, allow_patch=True)

    def _validation_metric_level(self) -> str:
        """Name the spatial level of validation metrics for result auditing."""

        return "patch" if self._inference_mode() == "patch" else "full_volume"

    def _run_sliding_window_inference(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Run formal full-volume inference through overlapped patch windows."""

        return run_sliding_window_reconstruction(batch=batch, config=self.config, forward_fn=self._forward_model)

    def _run_inference(self, batch: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run validation/test inference according to the configured protocol."""

        mode = self._inference_mode()
        if mode == "patch":
            batch = self._crop_validation_batch(batch)
            outputs = self._forward_model(batch)
        elif mode == "full_volume":
            outputs = self._forward_model(batch)
        else:
            outputs = self._run_sliding_window_inference(batch)
        return outputs, batch

    def _gate_visualization_mode(self) -> str:
        """Resolve how gate maps should be generated for mechanism visualization."""

        mode = str(self.config.get("visualization", {}).get("gate_mode", "full_volume")).lower()
        aliases = {
            "patch": "fixed_patch",
            "fixed_roi": "fixed_patch",
            "full": "full_volume",
            "sliding": "sliding_window_debug",
            "sliding_window": "sliding_window_debug",
        }
        mode = aliases.get(mode, mode)
        allowed = {"fixed_patch", "full_volume", "sliding_window_debug", "none"}
        if mode not in allowed:
            raise ValueError(f"Unsupported visualization.gate_mode={mode}. Allowed: {sorted(allowed)}")
        return mode

    def _gate_visualization_patch_size(self, spatial_shape: tuple[int, int, int]) -> tuple[int, int, int]:
        """Return the fixed ROI size used for gate mechanism figures."""

        raw_size = self.config.get("visualization", {}).get("gate_patch_size") or self.config.get("data", {}).get("patch_size", spatial_shape)
        return tuple(min(int(size), dim) for size, dim in zip(raw_size, spatial_shape))

    def _crop_gate_visualization_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Crop a deterministic fixed patch for gate mechanism visualization."""

        spatial_shape = tuple(int(dim) for dim in batch["target_hr"].shape[-3:])
        patch_size = self._gate_visualization_patch_size(spatial_shape)
        starts = self._validation_patch_start(batch, patch_size)
        cropped: dict[str, Any] = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                cropped[key] = self._crop_tensor_like_volume(value, starts, patch_size, source_shape=spatial_shape)
            elif isinstance(value, dict):
                cropped[key] = {
                    item_key: self._crop_tensor_like_volume(item_value, starts, patch_size, source_shape=spatial_shape)
                    if isinstance(item_value, torch.Tensor)
                    else item_value
                    for item_key, item_value in value.items()
                }
            else:
                cropped[key] = value
        cropped["gate_visualization_patch_start"] = starts
        cropped["gate_visualization_patch_size"] = patch_size
        return cropped

    def _gate_visualization_outputs(
        self,
        batch: dict[str, Any],
        outputs: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, dict[str, Any], str]:
        """Generate gate maps with a protocol that avoids stitched gate seams."""

        mode = self._gate_visualization_mode()
        if mode == "none":
            return None, batch, "none"
        if mode == "sliding_window_debug":
            return outputs, batch, "sliding_window_debug"
        if mode == "full_volume":
            return self._forward_model(batch), batch, "full_volume"
        gate_batch = self._crop_gate_visualization_batch(batch)
        return self._forward_model(gate_batch), gate_batch, "fixed_patch"

    def _save_visual_batch(self, epoch: int, batch: dict[str, Any], outputs: dict[str, Any], batch_index: int) -> None:
        case_id = batch["case_id"][0]
        if not self._should_save_visual_case(case_id, batch_index):
            return
        case_dir = ensure_dir(self.vis_dir / f"epoch_{epoch:03d}" / case_id)
        recon = outputs["recon_hr"][0]
        target = batch["target_hr"][0]
        input_lr = batch["target_lr_interp"][0]
        reference = batch["reference_hr"][0]
        reference_edge = batch["reference_edge"][0]
        residual = outputs["residual"][0]
        confidence = outputs.get("confidence")
        confidence = confidence[0] if confidence is not None else None
        error_map = torch.abs(recon - target)
        full_gate_foreground = self._valid_mask_for_item(batch, 0)
        layout = prepare_case_layout(case_dir)
        input_path = volume_output_path(case_dir, "input_lr_interp")
        reference_path = volume_output_path(case_dir, "reference_hr")
        reference_edge_path = volume_output_path(case_dir, "reference_edge")
        recon_path = volume_output_path(case_dir, "recon_hr")
        residual_path = volume_output_path(case_dir, "residual")
        target_path = volume_output_path(case_dir, "target_hr")
        error_path = volume_output_path(case_dir, "error_map")
        confidence_path = volume_output_path(case_dir, "confidence_map")
        confidence_contrast_path = view_output_path(case_dir, "confidence_contrast")
        fixed_patch_gate_path: str | None = None

        save_nifti(input_lr, input_path)
        save_nifti(reference, reference_path)
        save_nifti(reference_edge, reference_edge_path)
        save_nifti(recon, recon_path)
        save_nifti(residual, residual_path)
        save_nifti(target, target_path)
        save_nifti(error_map, error_path)
        if confidence is not None:
            save_confidence_artifacts(
                confidence,
                confidence_path,
                view_output_path(case_dir, "confidence"),
                confidence_contrast_path,
            )
        gate_outputs, gate_batch, gate_mode = self._gate_visualization_outputs(batch, outputs)
        if gate_outputs is not None:
            gate_foreground = self._valid_mask_for_item(gate_batch, 0)
            gate_dir = ensure_dir(resolve_gate_output_dir(case_dir, gate_mode))
            if gate_mode == "fixed_patch":
                fixed_patch_gate_path = str(gate_dir)
            for scale_name, gate_dict in gate_outputs["gate_maps"].items():
                artifact_paths = gate_artifact_paths(gate_dir, scale_name)
                save_gate_artifacts(
                    gate_dict,
                    artifact_paths["nifti"],
                    three_view_png_path=artifact_paths["three_view"],
                    foreground_mask=gate_foreground,
                    masked_png_path=(
                        artifact_paths["masked_three_view"]
                        if bool(self.config.get("visualization", {}).get("save_masked_gate", False))
                        else None
                    ),
                    contrast_png_path=artifact_paths.get("contrast_three_view"),
                    stats_path=artifact_paths.get("stats"),
                )
            if bool(self.config.get("visualization", {}).get("save_sliding_window_gate_debug", False)) and gate_mode != "sliding_window_debug":
                sliding_gate_dir = ensure_dir(resolve_gate_output_dir(case_dir, "sliding_window_debug"))
                for scale_name, gate_dict in outputs["gate_maps"].items():
                    artifact_paths = gate_artifact_paths(sliding_gate_dir, scale_name)
                    save_gate_artifacts(
                        gate_dict,
                        artifact_paths["nifti"],
                        three_view_png_path=artifact_paths["three_view"],
                        foreground_mask=full_gate_foreground,
                        contrast_png_path=artifact_paths.get("contrast_three_view"),
                        stats_path=artifact_paths.get("stats"),
                    )
        if batch.get("seg_mask") is not None:
            save_nifti(batch["seg_mask"][0], volume_output_path(case_dir, "seg"))
        save_three_view_png(recon, view_output_path(case_dir, "recon"), title=f"{case_id} recon")
        save_three_view_png(reference_edge, view_output_path(case_dir, "reference_edge"), cmap="magma", title=f"{case_id} reference edge")
        if bool(self.config.get("visualization", {}).get("save_debug_single_slice", False)):
            save_center_slice_png(recon, view_output_path(case_dir, "recon_axial", debug=True), cmap="gray")
            save_center_slice_png(reference_edge, view_output_path(case_dir, "reference_edge_axial", debug=True), cmap="magma")
        save_case_comparison_panel(
            {
                "Input": input_lr,
                "Reference": reference,
                "Recon": recon,
                "GT": target,
            },
            layout["views"] / "comparison_panel.png",
        )
        self.visualization_index_logger.log(
            {
                "case_id": case_id,
                "epoch": epoch,
                "checkpoint": str(self.ckpt_dir / "latest.ckpt"),
                "target_lr_interp_path": str(input_path),
                "reference_hr_path": str(reference_path),
                "target_hr_path": str(target_path),
                "recon_hr_path": str(recon_path),
                "residual_path": str(residual_path),
                "error_map_path": str(error_path),
                "reference_edge_path": str(reference_edge_path),
                "confidence_map_path": str(confidence_path) if confidence is not None else "",
                "confidence_contrast_path": str(confidence_contrast_path) if confidence is not None else "",
                "fixed_patch_gate_path": fixed_patch_gate_path,
            }
        )

    def _sync_device(self) -> None:
        """Synchronize CUDA so validation timing reflects completed work."""

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _validation_verbose(self) -> bool:
        """Whether to print per-case validation progress to the foreground console."""

        return bool(self.config.get("evaluation", {}).get("verbose", True))

    def _validation_realtime_metric_keys(self) -> list[str]:
        """Small set of validation metrics worth printing live."""

        configured = self.config.get("evaluation", {}).get("realtime_metrics")
        if configured:
            return [str(key) for key in configured]
        return ["psnr", "ssim", "throughplane_ssim", "gcc", "mae", "hfen"]

    @staticmethod
    def _format_metric_value(value: Any) -> str:
        """Format metric values compactly for foreground logs."""

        if isinstance(value, (int, float)):
            return f"{float(value):.4f}"
        return str(value)

    @staticmethod
    def _optional_metric(row: dict[str, Any], key: str) -> Any:
        value = row.get(key)
        if isinstance(value, (int, float)):
            return float(value)
        return None

    @staticmethod
    def _first_present_metric(row: dict[str, Any], keys: list[str]) -> Any:
        """Return the first present metric, preserving valid zero values."""

        for key in keys:
            if key in row:
                return BaseTrainer._optional_metric(row, key)
        return None

    def _validation_metric_prefix(self) -> str:
        """Return the CSV prefix for validation metrics at the active spatial level."""

        return "fullval" if self._validation_metric_level() == "full_volume" else "patch_val"

    def _prefixed_validation_metrics(self, metrics: dict[str, Any]) -> dict[str, Any]:
        prefix = self._validation_metric_prefix()
        return {
            f"{prefix}_{key}_mean": float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and key not in {"epoch"}
        }

    def _copy_metric_artifacts(self) -> None:
        """Mirror legacy root metric CSVs into metrics/ without changing old paths."""

        for filename in ["per_case_metrics.csv", "image_metrics.csv", "val_case_log.csv", "statistics.json"]:
            source = self.output_dir / filename
            if source.exists():
                shutil.copy2(source, self.metrics_dir / filename)

    def _log_validation_summary(
        self,
        *,
        epoch: int,
        image_rows: list[dict[str, Any]],
        aggregate: dict[str, Any],
        processed_cases: int,
    ) -> None:
        """Append an epoch-level validation summary with explicit metric level."""

        row: dict[str, Any] = {
            "epoch": epoch,
            "metric_level": self._validation_metric_level(),
            "inference_mode": self._inference_mode(),
            "roi_size": "|".join(map(str, self.config.get("evaluation", {}).get("inference", {}).get("roi_size", []))),
            "overlap": self.config.get("evaluation", {}).get("inference", {}).get("overlap"),
            "checkpoint": str(self.ckpt_dir / "latest.ckpt"),
            "n_cases": processed_cases,
        }
        df = pd.DataFrame(image_rows)
        numeric_df = df.select_dtypes(include=["number"]) if not df.empty else pd.DataFrame()
        for metric_name in ["psnr", "ssim", "mae", "hfen", "gcc", "throughplane_ssim"]:
            values = numeric_df[metric_name].dropna() if metric_name in numeric_df else pd.Series(dtype=float)
            prefix = self._validation_metric_prefix()
            row[f"{prefix}_{metric_name}_mean"] = float(values.mean()) if not values.empty else None
            row[f"{prefix}_{metric_name}_std"] = float(values.std(ddof=1)) if len(values) > 1 else (0.0 if len(values) == 1 else None)
            row[f"{prefix}_{metric_name}_median"] = float(values.median()) if not values.empty else None
        for key, value in aggregate.items():
            if key.startswith("loss_"):
                row[f"validation_{key}"] = float(value) if isinstance(value, (int, float)) else None
        self.summary_metrics_logger.log(row)
        self._copy_metric_artifacts()

    @staticmethod
    def _seg_nonzero_ratio(batch: dict[str, Any]) -> float | None:
        seg_mask = batch.get("seg_mask")
        if not isinstance(seg_mask, torch.Tensor):
            return None
        return float((seg_mask > 0).float().mean().detach().item())

    def _training_epoch_row(
        self,
        *,
        epoch: int,
        train_metrics: dict[str, float],
        optimizer_steps: int,
        epoch_seconds: float,
        iteration_seconds: list[float],
    ) -> dict[str, Any]:
        """Normalize phase-specific loss names into a stable epoch CSV row."""

        row: dict[str, Any] = {
            "epoch": epoch,
            "iteration": optimizer_steps,
            "metric_level": "train_patch",
            "train_loss_total": self._optional_metric(train_metrics, "loss"),
            "train_loss_reconstruction": self._optional_metric(train_metrics, "rec"),
            "train_loss_ssim": self._optional_metric(train_metrics, "ssim"),
            "train_loss_gradient": self._optional_metric(train_metrics, "grad"),
            "train_loss_edge": self._first_present_metric(train_metrics, ["edge_lesion", "gate_edge"]),
            "train_loss_lesion": self._optional_metric(train_metrics, "lesion"),
            "train_loss_gate_lesion": self._optional_metric(train_metrics, "gate_lesion"),
            "train_seg_nonzero_ratio": self._optional_metric(train_metrics, "seg_nonzero_ratio"),
            "train_loss_confidence": self._optional_metric(train_metrics, "confidence"),
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "iteration_time": float(np.mean(iteration_seconds)) if iteration_seconds else None,
            "epoch_time": epoch_seconds,
            "gpu_memory_mb": (
                float(torch.cuda.max_memory_allocated(self.device) / (1024**2))
                if self.device.type == "cuda"
                else None
            ),
        }
        for key, value in train_metrics.items():
            row[f"loss_avg_{key}"] = float(value) if isinstance(value, (int, float)) else None
        return row

    def _run_summary_payload(
        self,
        *,
        status: str,
        final_epoch: int | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        final_metrics = {
            "fullval_psnr_mean": self.latest_val_aggregate.get("psnr"),
            "fullval_ssim_mean": self.latest_val_aggregate.get("ssim"),
            "fullval_mae_mean": self.latest_val_aggregate.get("mae"),
            "fullval_hfen_mean": self.latest_val_aggregate.get("hfen"),
        }
        payload = {
            "status": status,
            "error": error,
            "best_checkpoint": self.best_checkpoint_payload.get("path"),
            "best_epoch": self.best_checkpoint_payload.get("epoch"),
            "monitor": "fullval_ssim",
            "monitor_mode": "max",
            "best_monitor_value": self.best_checkpoint_payload.get("value"),
            "final_epoch": final_epoch,
            "final_metrics": final_metrics,
            "num_train_cases": self.data_manifest.get("num_train_cases", 0),
            "num_val_cases": self.data_manifest.get("num_val_cases", 0),
            "output_dir": str(self.output_dir),
        }
        return payload

    def _save_run_summary(self, payload: dict[str, Any]) -> None:
        save_json(payload, self.output_dir / "run_summary.json")

    def _forward_model(self, batch: dict[str, Any]) -> dict[str, Any]:
        return forward_reconstruction_model(self.model, batch)

    def train_one_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        if hasattr(self.train_loader.dataset, "set_epoch"):
            self.train_loader.dataset.set_epoch(epoch - 1)
        epoch_start = time.perf_counter()
        iteration_seconds: list[float] = []
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        totals: dict[str, float] = defaultdict(float)
        optimizer_steps = 0
        progress = tqdm(self.train_loader, desc=f"train {epoch}", leave=False)
        for step, batch in enumerate(progress, start=1):
            iteration_start = time.perf_counter()
            batch = self.move_batch_to_device(batch)
            self.optimizer.zero_grad(set_to_none=True)
            with autocast_context(self.device.type, enabled=self.amp_enabled, dtype=self.amp_dtype):
                outputs = self._forward_model(batch)
                loss_dict = self.compute_loss(outputs, batch)
                loss = loss_dict["loss"]
            if not torch.isfinite(loss.detach()):
                info = batch.get("degradation_info", {})
                self.nonfinite_logger.log(
                    {
                        "epoch": epoch,
                        "batch_index": step,
                        "global_step": self.global_step,
                        "case_id": "|".join(map(str, batch.get("case_id", []))),
                        "levels": "|".join(map(str, info.get("level", []))),
                        "actual_scales": "|".join(map(str, info.get("actual_scale", []))),
                        "reason": "nonfinite_loss",
                    }
                )
                self.optimizer.zero_grad(set_to_none=True)
                progress.set_postfix(loss="nan(skip)")
                continue
            self.scaler.scale(loss).backward()
            if self.scaler.is_enabled():
                self.scaler.unscale_(self.optimizer)
            grad_clip_norm = float(self.config["training"].get("grad_clip_norm", 0.0) or 0.0)
            grad_norm = float("nan")
            if grad_clip_norm > 0:
                grad_norm = float(clip_grad_norm_(self.model.parameters(), grad_clip_norm))
            if (
                bool(self.config["training"].get("skip_nonfinite_grads", True))
                and not self.scaler.is_enabled()
                and self._has_nonfinite_gradients()
            ):
                info = batch.get("degradation_info", {})
                self.nonfinite_logger.log(
                    {
                        "epoch": epoch,
                        "batch_index": step,
                        "global_step": self.global_step,
                        "case_id": "|".join(map(str, batch.get("case_id", []))),
                        "levels": "|".join(map(str, info.get("level", []))),
                        "actual_scales": "|".join(map(str, info.get("actual_scale", []))),
                        "reason": "nonfinite_grad",
                    }
                )
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.update()
                progress.set_postfix(loss="grad_nan(skip)")
                continue
            scale_before_step = self.scaler.get_scale() if self.scaler.is_enabled() else None
            self.scaler.step(self.optimizer)
            self.scaler.update()
            optimizer_step_skipped = (
                self.scaler.is_enabled()
                and scale_before_step is not None
                and self.scaler.get_scale() < scale_before_step
            )
            if optimizer_step_skipped:
                self.optimizer.zero_grad(set_to_none=True)
                progress.set_postfix(loss="amp_skip")
                continue
            self.global_step += 1
            optimizer_steps += 1
            for key, value in loss_dict.items():
                totals[key] += float(value.detach().item())
            seg_ratio = self._seg_nonzero_ratio(batch)
            if seg_ratio is not None:
                totals["seg_nonzero_ratio"] += seg_ratio
            row = {
                "epoch": epoch,
                "step": self.global_step,
                "lr": float(self.optimizer.param_groups[0]["lr"]),
                "grad_norm": grad_norm,
                **{key: float(value.detach().item()) for key, value in loss_dict.items()},
            }
            self.logger.log_train(self.global_step, row)
            self._log_degradation(epoch, step, batch)
            progress.set_postfix(loss=f"{float(loss.detach().item()):.4f}")
            iteration_seconds.append(time.perf_counter() - iteration_start)
        if optimizer_steps > 0:
            self.scheduler.step()
        train_metrics = {key: value / max(len(self.train_loader), 1) for key, value in totals.items()}
        epoch_seconds = time.perf_counter() - epoch_start
        self.training_epoch_logger.log(
            self._training_epoch_row(
                epoch=epoch,
                train_metrics=train_metrics,
                optimizer_steps=optimizer_steps,
                epoch_seconds=epoch_seconds,
                iteration_seconds=iteration_seconds,
            )
        )
        return train_metrics

    def validate(self, epoch: int) -> dict[str, Any]:
        if self.val_loader is None:
            return {"aggregate": {}}
        self.model.eval()
        image_rows: list[dict[str, Any]] = []
        val_loss_totals: dict[str, float] = defaultdict(float)
        val_loss_count = 0
        max_val_cases = self._max_val_cases()
        processed_cases = 0
        verbose = self._validation_verbose()
        realtime_metric_keys = self._validation_realtime_metric_keys()
        if verbose:
            max_text = "all" if max_val_cases is None else str(max_val_cases)
            print(f"[val] epoch={epoch} start max_cases={max_text}", flush=True)
        with torch.no_grad():
            for batch_index, batch in enumerate(self.val_loader):
                if max_val_cases is not None and processed_cases >= max_val_cases:
                    break
                batch_start_time = time.perf_counter()
                batch = self.move_batch_to_device(batch)
                self._sync_device()
                data_seconds = time.perf_counter() - batch_start_time
                forward_start_time = time.perf_counter()
                with autocast_context(self.device.type, enabled=self.amp_enabled, dtype=self.amp_dtype):
                    outputs, batch = self._run_inference(batch)
                    loss_dict = self.compute_loss(outputs, batch)
                self._sync_device()
                forward_seconds = time.perf_counter() - forward_start_time
                loss = loss_dict.get("loss")
                loss_value = float("nan")
                if loss is not None and torch.isfinite(loss.detach()):
                    loss_value = float(loss.detach().item())
                    for key, value in loss_dict.items():
                        val_loss_totals[key] += float(value.detach().item())
                    val_loss_count += 1
                batch_cases = list(batch["case_id"])
                if max_val_cases is not None:
                    remaining = max_val_cases - processed_cases
                    batch_cases = batch_cases[:remaining]
                for item_index, case_id in enumerate(batch_cases):
                    metric_start_time = time.perf_counter()
                    image_row = self.image_evaluator.evaluate_case(
                        case_id=case_id,
                        pred=outputs["recon_hr"][item_index],
                        target=batch["target_hr"][item_index],
                        seg_mask=None if batch["seg_mask"] is None else batch["seg_mask"][item_index],
                        valid_mask=None if batch.get("valid_mask") is None else batch["valid_mask"][item_index],
                    )
                    image_row.update(
                        {
                            "epoch": epoch,
                            "metric_level": self._validation_metric_level(),
                            "inference_mode": self._inference_mode(),
                            "checkpoint": str(self.ckpt_dir / "latest.ckpt"),
                        }
                    )
                    metrics_seconds = time.perf_counter() - metric_start_time
                    image_rows.append(image_row)
                    metric_summary = {
                        key: image_row.get(key)
                        for key in realtime_metric_keys
                        if key in image_row
                    }
                    log_row = {
                        "epoch": epoch,
                        "batch_index": batch_index,
                        "case_id": case_id,
                        "checkpoint": str(self.ckpt_dir / "latest.ckpt"),
                        "metric_level": self._validation_metric_level(),
                        "inference_mode": self._inference_mode(),
                        "roi_size": "|".join(map(str, self.config.get("evaluation", {}).get("inference", {}).get("roi_size", []))),
                        "overlap": self.config.get("evaluation", {}).get("inference", {}).get("overlap"),
                        "loss": loss_value,
                        "data_seconds": data_seconds,
                        "forward_seconds": forward_seconds,
                        "metrics_seconds": metrics_seconds,
                        **metric_summary,
                    }
                    self.val_case_logger.log(log_row)
                    self.metrics_val_case_logger.log(log_row)
                    if verbose:
                        metric_text = " ".join(
                            f"{key}={self._format_metric_value(value)}" for key, value in metric_summary.items()
                        )
                        print(
                            f"[val] epoch={epoch} case={processed_cases + item_index + 1}"
                            f"/{max_val_cases or '?'} id={case_id} "
                            f"data={data_seconds:.1f}s forward={forward_seconds:.1f}s "
                            f"metrics={metrics_seconds:.1f}s loss={loss_value:.4f} {metric_text}",
                            flush=True,
                        )
                processed_cases += len(batch_cases)
                vis_every = int(self.config["output"].get("vis_every_n_epochs", 1))
                final_epoch = int(self.config["training"]["epochs"])
                if epoch % vis_every == 0 or epoch == final_epoch:
                    save_start_time = time.perf_counter()
                    self._save_visual_batch(epoch, batch, outputs, batch_index)
                    save_seconds = time.perf_counter() - save_start_time
                    if verbose and self._should_save_visual_case(batch["case_id"][0], batch_index):
                        print(
                            f"[val] epoch={epoch} case={batch['case_id'][0]} "
                            f"save_visuals={save_seconds:.1f}s",
                            flush=True,
                        )
        image_summary = self.image_evaluator.export(image_rows)
        aggregate = {key: value["mean"] for key, value in image_summary.items()}
        if val_loss_count > 0:
            aggregate.update(
                {
                    f"loss_{'total' if key == 'loss' else key}": value / val_loss_count
                    for key, value in val_loss_totals.items()
                }
            )
        self.latest_val_aggregate = dict(aggregate)
        self._log_validation_summary(
            epoch=epoch,
            image_rows=image_rows,
            aggregate=aggregate,
            processed_cases=processed_cases,
        )
        self.logger.log_val(
            epoch,
            {
                "epoch": epoch,
                "metric_level": self._validation_metric_level(),
                "inference_mode": self._inference_mode(),
                **self._prefixed_validation_metrics(aggregate),
                **aggregate,
            },
        )
        if verbose:
            summary_text = " ".join(
                f"{key}={self._format_metric_value(aggregate[key])}"
                for key in realtime_metric_keys
                if key in aggregate
            )
            print(f"[val] epoch={epoch} done cases={processed_cases} {summary_text}", flush=True)
        return {"aggregate": aggregate, "image_rows": image_rows}

    def _report_epoch_progress(
        self,
        epoch: int,
        epochs: int,
        train_metrics: dict[str, float],
        aggregate: dict[str, Any],
        score: float,
        best_score: float,
        epoch_seconds: float,
    ) -> None:
        """Print the key per-epoch metrics and append the same line to the progress log."""
        # Six key metrics: optimisation, intensity fidelity, structure fidelity, sharpness.
        train_total = train_metrics.get("loss_total", train_metrics.get("loss"))
        fields = [f"epoch={epoch}/{epochs}"]
        if train_total is not None:
            fields.append(f"train_loss={self._format_metric_value(train_total)}")
        for key in ("psnr", "ssim"):
            if key in train_metrics:
                fields.append(f"train_{key}={self._format_metric_value(train_metrics[key])}")
        val_keys = ("loss_total", "psnr", "ssim", "nrmse", "hfen")
        if aggregate:
            for key in val_keys:
                if key in aggregate and not np.isnan(float(aggregate[key])):
                    fields.append(f"val_{key}={self._format_metric_value(aggregate[key])}")
            ssim_value = aggregate.get("ssim")
            if ssim_value is not None and not np.isnan(float(ssim_value)):
                if float(ssim_value) > getattr(self, "_progress_best_ssim", -float("inf")):
                    self._progress_best_ssim = float(ssim_value)
                    self._progress_best_ssim_epoch = epoch
            if getattr(self, "_progress_best_ssim_epoch", None):
                fields.append(
                    "best_val_ssim="
                    f"{self._format_metric_value(self._progress_best_ssim)}"
                    f"@{self._progress_best_ssim_epoch}"
                )
            fields.append(f"score={self._format_metric_value(score)}")
        else:
            fields.append("val=pending")
        lr_value = train_metrics.get("lr")
        if lr_value is not None:
            fields.append(f"lr={float(lr_value):.2e}")
        fields.append(f"sec={epoch_seconds:.0f}")
        remaining = max(epochs - epoch, 0)
        if remaining:
            eta_hours = remaining * epoch_seconds / 3600.0
            fields.append(f"eta={eta_hours:.1f}h")
        line = " ".join(fields)
        tag = getattr(self, "_progress_tag", "")
        if tag:
            line = f"[{tag}] {line}"
        print(f"[epoch] {line}", flush=True)
        progress_path = os.environ.get("WORK1_PROGRESS_LOG")
        if progress_path:
            Path(progress_path).parent.mkdir(parents=True, exist_ok=True)
            with Path(progress_path).open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")


    def train(self) -> Path:
        best_val_score = -float("inf")
        best_task_score = -float("inf")
        best_loss_value = float("inf")
        best_fullval_ssim = -float("inf")
        final_epoch_completed = self.start_epoch - 1
        epochs = int(self.config["training"]["epochs"])
        if self.resume_checkpoint and (self.ckpt_dir / "best_val.ckpt").exists():
            best_state = load_checkpoint(self.ckpt_dir / "best_val.ckpt", map_location="cpu")
            if best_state.get("val_metrics"):
                best_val_score = self._selector_score(best_state["val_metrics"])
        if self.resume_checkpoint and (self.ckpt_dir / "best_task.ckpt").exists():
            best_task_state = load_checkpoint(self.ckpt_dir / "best_task.ckpt", map_location="cpu")
            if best_task_state.get("val_metrics"):
                best_task_score = self._task_score(best_task_state["val_metrics"])
        if self.resume_checkpoint and (self.ckpt_dir / "best_loss.ckpt").exists():
            best_loss_state = load_checkpoint(self.ckpt_dir / "best_loss.ckpt", map_location="cpu")
            best_loss_metrics = best_loss_state.get("val_metrics") or {}
            if "loss_total" in best_loss_metrics:
                best_loss_value = float(best_loss_metrics["loss_total"])
            elif "loss" in best_loss_metrics:
                best_loss_value = float(best_loss_metrics["loss"])
        if self.resume_checkpoint and (self.ckpt_dir / "best_fullval_ssim.ckpt").exists():
            best_fullval_state = load_checkpoint(self.ckpt_dir / "best_fullval_ssim.ckpt", map_location="cpu")
            best_fullval_metrics = best_fullval_state.get("val_metrics") or {}
            if "ssim" in best_fullval_metrics:
                best_fullval_ssim = float(best_fullval_metrics["ssim"])
                self.best_checkpoint_payload = {
                    "path": str(self.ckpt_dir / "best_fullval_ssim.ckpt"),
                    "epoch": int(best_fullval_state.get("epoch", 0)),
                    "value": best_fullval_ssim,
                }
        try:
            self._save_run_summary(self._run_summary_payload(status="running", final_epoch=final_epoch_completed))
            for epoch in range(self.start_epoch, epochs + 1):
                self._progress_epoch_start = time.perf_counter()
                train_metrics = self.train_one_epoch(epoch)
                save_checkpoint(
                    self._checkpoint_state(epoch, extra={"train_metrics": train_metrics, "val_metrics": {}}),
                    self.ckpt_dir / "latest.ckpt",
                )
                val_payload = {"aggregate": {}}
                val_every = int(self.config["output"].get("val_every_n_epochs", 1))
                if self.val_loader is not None and (epoch % val_every == 0 or epoch == epochs):
                    val_payload = self.validate(epoch)
                score = self._selector_score(val_payload["aggregate"]) if val_payload["aggregate"] else -float("inf")
                task_score = self._task_score(val_payload["aggregate"]) if val_payload["aggregate"] else -float("inf")
                loss_value = float(val_payload["aggregate"].get("loss_total", float("inf"))) if val_payload["aggregate"] else float("inf")
                # Checkpoint selection uses the brain-mask SSIM (foreground_ssim):
                # the whole-volume SSIM is dominated by the constant background, so it
                # ranked checkpoints by background cleanliness instead of anatomy.
                fullval_ssim = (
                    float(
                        val_payload["aggregate"].get(
                            "foreground_ssim",
                            val_payload["aggregate"].get("ssim", -float("inf")),
                        )
                    )
                    if val_payload["aggregate"] and self._validation_metric_level() == "full_volume"
                    else -float("inf")
                )
                latest_extra = {
                    "train_metrics": train_metrics,
                    "val_metrics": val_payload["aggregate"],
                    "selector_score": score,
                    "task_score": task_score,
                    "loss_score": loss_value,
                    "fullval_ssim_score": fullval_ssim,
                    "checkpoint_monitor": "fullval_ssim",
                }
                save_checkpoint(
                    self._checkpoint_state(epoch, extra=latest_extra),
                    self.ckpt_dir / "latest.ckpt",
                )
                if score > best_val_score:
                    best_val_score = score
                    save_checkpoint(self._checkpoint_state(epoch, extra=latest_extra), self.ckpt_dir / "best_val.ckpt")
                if task_score > best_task_score:
                    best_task_score = task_score
                    save_checkpoint(self._checkpoint_state(epoch, extra=latest_extra), self.ckpt_dir / "best_task.ckpt")
                if loss_value < best_loss_value:
                    best_loss_value = loss_value
                    save_checkpoint(self._checkpoint_state(epoch, extra=latest_extra), self.ckpt_dir / "best_loss.ckpt")
                if fullval_ssim > best_fullval_ssim:
                    best_fullval_ssim = fullval_ssim
                    best_path = self.ckpt_dir / "best_fullval_ssim.ckpt"
                    save_checkpoint(self._checkpoint_state(epoch, extra=latest_extra), best_path)
                    self.best_checkpoint_payload = {
                        "path": str(best_path),
                        "epoch": epoch,
                        "value": best_fullval_ssim,
                    }
                self._report_epoch_progress(
                    epoch=epoch,
                    epochs=epochs,
                    train_metrics=train_metrics,
                    aggregate=val_payload["aggregate"],
                    score=score,
                    best_score=best_val_score,
                    epoch_seconds=time.perf_counter() - self._progress_epoch_start,
                )
                final_epoch_completed = epoch
            self._save_run_summary(
                self._run_summary_payload(status="completed", final_epoch=final_epoch_completed)
            )
        except Exception as exc:
            write_text(traceback.format_exc(), self.output_dir / "failure_traceback.txt")
            self._save_run_summary(
                self._run_summary_payload(
                    status="failed",
                    final_epoch=final_epoch_completed,
                    error=str(exc),
                )
            )
            self.logger.close()
            raise
        self.logger.close()
        return self.output_dir


