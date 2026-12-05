# Reconstruction experiment workflows

These scripts coordinate training, reconstruction export, and evaluation. They assume that the repository has been configured with local data paths, a subject-level split, and the checkpoint or predictions required by each stage. Inspect [config.py](config.py) and use the relevant script's `--help` output before launching a run.

| Entry point | Role |
| --- | --- |
| [run_main.py](run_main.py) | Main CMRG-Net workflow |
| [run_ablation.py](run_ablation.py) | Compare target-only, concatenation, channel-only, and full CMCS variants |
| [run_compare.py](run_compare.py) | Train or export external SR baselines |
| [run_downstream.py](run_downstream.py) | Evaluate reconstructed T2 with a fixed segmenter |
| [run_radiomics.py](run_radiomics.py) | Extract radiomic features and compare agreement with HR T2 |
| [run_report.py](run_report.py) | Summarize available evaluation outputs |

For the simplest training route, start with the [reconstruction guide](../../Ours/README.md). Baseline export uses [export_sr.py](../export_sr.py). The baseline adapters expect external implementations under `Others/third_party`; obtain those implementations from their original repositories and follow their license terms. Verify each dataset preset and output path before applying the workflow to MEN. Checkpoints and case-level study splits are outside this repository.
