# CMRG-Net reconstruction

This directory contains the model, acquisition-based degradation, training, and inference code. Run the commands below from the repository root unless indicated otherwise.

## Environment

Create a clean Python environment and install a CUDA-enabled PyTorch build compatible with your GPU and driver. Install the remaining requirements using:

```bash
python -m pip install -r Ours/requirements.txt
```

Dependency snapshots are available in [env](../env/). Use `python Ours/train.py --help` to check the training entry point after installation.

## Prepare the cohort

Place extracted BraTS case directories under a local data root. Each case should contain its T2-weighted image, T1CE reference, and tumor annotation. Generate a metadata table and statistics with:

```bash
python Ours/scripts/build_metadata.py --raw-root /path/to/brats-gli \
  --output Ours/data/metadata/brats_adult_full_metadata.csv \
  --stats-output Ours/data/metadata/brats_adult_full_stats.json
```

Supply a subject-level split CSV with `case_id` and `split` columns. The GLI preset expects `Ours/experiments/splits/BRATS_GLI_1251_1001_125_125_patientgrouped.csv`. Keep all examinations from a subject in the same partition. The MEN preset in [train.py](train.py) uses a legacy split filename. Check the cohort, file paths, and case counts against the manuscript before using it. Exact study split files are outside this repository.

## Train

After preparing metadata and splits, run from `Ours/` so relative data paths resolve against this directory:

```bash
cd Ours
python train.py --dataset full --group addcs --epochs 50 --output-root outputs/runs/gli
```

The ablation groups are `target_only` (T2 input only), `concat` (direct feature concatenation), and `addc` (channel modulation). `addcs` is the full channel–spatial model. The default configuration is [phase2_mask_preservation_v3.yaml](configs/phase2_mask_preservation_v3.yaml). Check the saved run configuration and checkpoint before exporting a reconstruction. The [workflow guide](../Others/pipeline/README.md) lists the export and evaluation stages.
