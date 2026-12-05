# Downstream tumor segmentation

The manuscript evaluates whether reconstructed T2 volumes retain information relevant to tumor delineation. Train a T2-only SegResNet on HR T2, then keep its weights fixed when evaluating HR, interpolated, and SR inputs on the same held-out cases. Results are reported for whole tumor (WT), tumor core (TC), and enhancing tumor (ET) using Dice and HD95.

## Inputs

Prepare BraTS case metadata, annotations, a subject-level split, and spatially aligned reconstruction exports. The data loader in [seg_data.py](downstream/seg_data.py) uses GLI paths by default. Update the cohort and split paths before evaluating MEN. Confirm that every input variant has the same case IDs and orientation.

## Entry points

- [train_segmentation.py](train_segmentation.py) trains the segmenter. Set `--input-mode t2_only --variant gt` for the manuscript's T2-only task. Set the epoch count, patch dimensions, and validation configuration to match the study protocol.
- [eval_downstream.py](eval_downstream.py) evaluates a trained model. Supply `--checkpoint`, `--variant-root`, and the export names under `--variants`. Use `--split test` for held-out evaluation.

Check each script's `--help` output for the accepted arguments. This repository does not distribute segmentation checkpoints or BraTS images.
