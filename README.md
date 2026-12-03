# DanioDecima Deep Learning Framework

A comprehensive deep learning framework for predicting single-cell RNA-seq expression from genomic DNA sequences in zebrafish development.

## Overview

DanioDecima extends the Borzoi architecture to predict cell-type-specific gene expression patterns across zebrafish developmental stages. The framework implements transfer learning from human and mouse models, enabling cross-species regulatory sequence analysis and synthetic regulatory element design.

![DanioDecima Framework](overview_schematic.png)

## Key Features

- **Multi-species Transfer Learning**: Systematic comparison of human vs. mouse pretrained models for zebrafish expression prediction
- **Cell-Type Specificity**: Predictions across 304 cell-type × developmental timepoint combinations
- **Attribution Analysis**: Model interpretability through genomic feature attribution to assess conservation confounding
- **Regulatory Element Design**: Directed evolution pipeline for generating cell-type-specific synthetic promoters
- **Comprehensive Evaluation**: Statistical framework for model performance assessment across developmental stages

## Framework Architecture

### Model Specifications
- **Input**: 5-channel sequences (4 DNA bases + gene mask, 524,288bp windows)
- **Architecture**: 7 CNN blocks + 8 Transformer blocks (1,920 embedding channels)
- **Output**: Cell-type-specific expression predictions via exponential activation
- **Loss Function**: TaskWisePoissonMultinomialLoss (Poisson + multinomial components)

### Experimental Design
- **16 Model Configurations**: 4 initialization strategies × 4 replicates each
- **Initialization Types**: Random, Human-Borzoi, Human-Decima, Mouse-Borzoi pretraining
- **Training**: Early stopping, gradient accumulation, distributed GPU compute via SLURM

## Analytical Workflows

1. **Data Exploration**: Single-cell preprocessing, variance analysis, conservation metrics
2. **Model Training**: Distributed training pipeline with systematic experimental design
3. **Prediction Generation**: Scalable inference with sequence augmentation
4. **Performance Evaluation**: Cell-type-specific metrics and developmental stage analysis
5. **Attribution Analysis**: InputXGradient interpretability and conservation confounding assessment
6. **Regulatory Design**: Evolutionary optimization of synthetic regulatory elements

## Key Results

- **Transfer Learning Effectiveness**: Quantified performance gains from cross-species pretraining
- **Developmental Patterns**: Temporal prediction accuracy across zebrafish embryogenesis
- **Conservation Analysis**: Assessment of model reliance on evolutionary vs. regulatory signals
- **Synthetic Design**: Generated cell-type-specific promoter elements with motif analysis

## Repository Structure

```
daniodecima-applications-main/notebooks/
├── 0_sc_data_prep/      # Single-cell preprocessing; build_pseudobulk.py rebuilds the target
├── 2_dataset/           # Data exploration and preprocessing
├── 4_evaluation/        # Model evaluation and performance analysis
├── 5_specificity/       # Attribution analysis pipeline
└── 9_design/           # Regulatory element design workflows

daniodecima-main/scripts/
├── decima_finetune.py          # Model training
├── decima_predictions.py       # Prediction generation
└── submit_*.sh                 # SLURM job submission scripts
```

## Reproducing the training target

The model's target is 304 pseudobulks, one for each (developmental timepoint, fine cell-type
label) pair, pooled from 120,444 cells across ten timepoints.

The fine cell-type labels are published in the ten per-stage Zebrahub files (figshare 20510367),
each in the obs column `zebrafish_anatomy_ontology_class`. The merged atlas
`zf_atlas_full_v4_release.h5ad` reuses that same column name for a coarse 10-class label, so the
fine labels are not visible in the merged file. The file
`daniodecima-applications-main/notebooks/0_sc_data_prep/annotation_fine_celltypes.csv` restores
the fine label for every cell, keyed by `cell_id` (the atlas barcode).

To rebuild the 304-pseudobulk count matrix from the public atlas and that CSV, in an environment
with scanpy ≥ 1.10 and anndata ≥ 0.11:

```bash
python daniodecima-applications-main/notebooks/0_sc_data_prep/build_pseudobulk.py \
    --atlas zf_atlas_full_v4_release.h5ad \
    --out zebrahub_pseudobulk_counts.h5ad
```

The script maps the fine label and the timepoint onto the atlas cells by barcode, sums
`layers['counts']` over each group, and asserts 304 pseudobulks, 154 labels and 120,444 cells. On
the released inputs the summed counts match the training target on all 31,767 shared genes.

When you compare counts against the processed target, align genes by its `var['gene']` column, not
the var index: about 2% of index labels carry permuted duplicate-symbol suffixes, so a var-index
lookup returns the wrong row for those genes.

The downstream processing that produced the model's HDF5 input (gene filtering to 31,767 genes,
the per-million and log1p layers, the GRCz11 intervals, and the chromosome split) is not
reproduced by this script. The file `zf-prep.py` in the same directory is an unrelated earlier
analysis and does not build this target.

## Requirements

- PyTorch Lightning
- Captum (attribution analysis)
- scanpy (single-cell analysis)
- SLURM (distributed computing)
- GPU compute (H100/H200 recommended)

## Usage

### Model Training
```bash
sbatch daniodecima-main/scripts/submit_decima_finetune.sh
```

This launcher runs `daniodecima-main/scripts/decima_finetune.py`, which trained the sixteen
released Zebrahub checkpoints. `scripts/finetune.py`, `scripts/submit_decima.sh` and
`notebooks/3_training/01_finetune.*` are earlier entry points. They did not produce the released
checkpoints, and their settings differ from the released runs.

### Generate Predictions
```bash
sbatch daniodecima-applications-main/notebooks/4_evaluation/00_submit_predict_decima.sh
```

### Attribution Analysis
```bash
sbatch daniodecima-applications-main/notebooks/5_specificity/00_submit_combined_attributions.sh
```

The attribution analysis uses 1,135 held-out test genes. They are the test genes in the
attribution table (3,483 genes) that are also in
`daniodecima-applications-main/notebooks/2_dataset/highly_variable_genes.txt` (8,579 genes). That
list is scanpy's highly-variable-gene call on the processed training target, and
`build_highly_variable_genes.py` in the same directory records the call. The original list file
was not kept, so this copy was regenerated on 2026-12-03 with scanpy 1.10.4. It gives the same
1,135 genes. `04_analyze_attributions_celltypes_decima.ipynb` reads the list from an absolute
path, so point that path at this file, and match genes on the table's `gene` column.

### Regulatory Element Design
```bash
sbatch daniodecima-applications-main/notebooks/9_design/00_submit_evolve_combined.sh
```

## Citation

**Primary Framework:**
```bibtex
@article{lal2024decoding,
  title={Decoding sequence determinants of gene expression in diverse cellular and disease states},
  author={Lal, Avantika and Karollus, Alexander and Gunsalus, Laura and Garfield, David and Nair, Surag and Tseng, Alex M and Gordon, M Grace and Blischak, John and van de Geijn, Bryce and Bhangale, Tushar and others},
  journal={bioRxiv},
  pages={2024--10},
  year={2024},
  publisher={Cold Spring Harbor Laboratory}
}

```

**ZebraHub Dataset:**
```bibtex
@article{lange2024multimodal,
  title={A multimodal zebrafish developmental atlas reveals the state-transition dynamics of late-vertebrate pluripotent axial progenitors},
  author={Lange, Merlin and Granados, Alejandro and VijayKumar, Shruthi and Bragantini, Jord{\~a}o and Ancheta, Sarah and Kim, Yang-Joon and Santhosh, Sreejith and Borja, Michael and Kobayashi, Hirofumi and McGeever, Erin and others},
  journal={Cell},
  volume={187},
  number={23},
  pages={6742--6759},
  year={2024},
  publisher={Elsevier}
}
```

**This Work:**
```bibtex
@article{daniodecima2025,
  title={DanioDecima: A DNA sequence-to-function model of zebrafish embryogenesis},
  author={Voges, Mathias, et al.},
  journal={In preparation},
  year={2025}
}
```

## Project Status

This project accompanies the DanioDecima manuscript (in preparation). It is maintained for reproducibility of the published results; critical bug fixes will be made as required. Issues and pull requests are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## Contributing

We warmly welcome contributions from the community! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for how to get started.

This project adheres to the Contributor Covenant [code of conduct](https://github.com/chanzuckerberg/.github/blob/master/CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code. Please report unacceptable behavior to opensource@chanzuckerberg.com.

## Reporting Security Issues

If you believe you have found a security issue, please responsibly disclose by contacting us at security@biohub.org. See [SECURITY.md](SECURITY.md) for details.

## License

See [LICENSE.md](LICENSE.md). This repository is a derivative work of [Genentech/decima](https://github.com/Genentech/decima) and [Genentech/decima-applications](https://github.com/Genentech/decima-applications) and inherits their Non-Commercial Software License v1.0 (commercial use prohibited). Per-fork details are documented in `daniodecima-main/FORK_NOTES.md` and `daniodecima-applications-main/FORK_NOTES.md`. See [NOTICE](NOTICE) for upstream attribution and citation guidance.
