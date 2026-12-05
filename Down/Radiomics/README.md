# Radiomic feature agreement

This workflow evaluates preservation of quantitative imaging features in reconstructed T2. Compare each reconstruction with HR T2 using the same tumor annotation and eligible voxels for both inputs. The analysis summarizes feature-level agreement with the intraclass correlation coefficient (ICC) and concordance correlation coefficient (CCC).

## Setup and inputs

Install the [radiomics requirements](../../env/requirements-radiomics.txt) in an isolated environment. Provide spatially aligned T2 exports, the corresponding annotations, and the held-out case list. [eval_radiomics.py](eval_radiomics.py) uses GLI paths by default. Review its export root, split file, feature classes, and bin width before changing cohorts.

## Run the analysis

From the repository root, use `python Down/Radiomics/eval_radiomics.py --help` to inspect the interface.

1. Run the `extract` stage with `--split test` and the relevant reconstruction names under `--variants`.
2. Pass the merged feature CSV to `analyze` using `--features`.
3. Verify the feature classes and count against the manuscript's 93-feature analysis. Report valid case-pair counts by region when summarizing ICC and CCC.

The equivalent tumor regions and paired subjects must be used for all compared image variants.
