# CMRG-Net

**Lightweight Cross-Modal Reference-Guided 3D Super-Resolution for Brain MRI**

CMRG-Net reconstructs low-resolution, thick-slice T2-weighted brain MRI using a high-resolution contrast-enhanced T1-weighted (T1CE) sequence acquired from the same subject. Separate anisotropic 3D encoders process the target and reference inputs. Cross-modal channel–spatial fusion (CMCS) modulates reference features at three scales, and an acquisition-conditioned decoder predicts a residual on the reconstruction grid.

The model has **0.593 million parameters**. The manuscript evaluates reconstruction on the BraTS 2023 adult glioma (GLI) and meningioma (MEN) cohorts, including image quality, T2-only tumor segmentation, and radiomic feature agreement.

## Getting started

1. Clone the repository with `git clone https://github.com/krisxiong/CMRG-Net.git`.
2. Create an isolated Python environment with a CUDA-enabled PyTorch installation. See the [SR setup guide](Ours/README.md) for dependency files and commands.
3. Obtain the BraTS 2023 [GLI](https://www.synapse.org/Synapse:syn51514105) and [MEN](https://www.synapse.org/Synapse:syn51514106) datasets under their access terms. Prepare metadata and subject-level split files before training.
4. Start with the `addcs` training group. Use the [workflow guide](Others/pipeline/README.md) to locate reconstruction export and evaluation entry points.

## Repository layout

| Directory | Contents |
| --- | --- |
| [Ours](Ours/README.md) | Architecture, acquisition-based degradation, training, and SR export |
| [Others](Others/pipeline/README.md) | Experiment orchestration, baseline adapters, and reconstruction metrics |
| [Down/Segmentation](Down/Segmentation/README.md) | Fixed-segmenter evaluation of HR, interpolated, and reconstructed T2 |
| [Down/Radiomics](Down/Radiomics/README.md) | Feature extraction and agreement analysis |
| [env](env/) | Dependency specifications |

The repository contains source code and configurations. Datasets, case-level split lists, checkpoints, and experiment outputs are distributed separately, if available. Baseline adapters require the corresponding third-party implementations. Some entry points retain GLI defaults and need cohort-specific paths and configuration to run MEN. See the guide for each stage before attempting a full reproduction.

## Citation and contact

Zihao Xiong, Ruoyu Zhang, Jiawei Liang, Ming Yang, and Yu Sun. *Lightweight Cross-Modal Reference-Guided 3D Super-Resolution for Brain MRI*. Manuscript.

Corresponding author: Yu Sun (sunyu@seu.edu.cn).
