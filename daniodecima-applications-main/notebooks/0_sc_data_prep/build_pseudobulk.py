#!/usr/bin/env python3
"""Rebuild the DanioDecima Zebrahub training target: 304 cell-type-by-stage pseudobulks.

This is the minimal, self-contained recipe. It needs two public inputs:

  1. The merged Zebrahub atlas, ``zf_atlas_full_v4_release.h5ad`` (figshare 20510367),
     which carries the raw counts in ``layers['counts']``.
  2. ``annotation_fine_celltypes.csv`` (shipped next to this script), one row per cell,
     with the fine cell-type label in column ``zebrafish_anatomy_ontology_class``.

Why the CSV is needed: the fine label lives in the ten per-stage figshare files, each
under the column name ``zebrafish_anatomy_ontology_class``. The merged full atlas reuses
that same column name for a coarse 10-class label, so merging hides the fine label. The
CSV restores the fine label per cell, keyed by ``cell_id`` (the atlas barcode).

The script maps the fine label and the timepoint onto the atlas cells by barcode, then
sums ``layers['counts']`` over each ``(timepoint, fine label)`` group. Groups with fewer
than ``--min-cells`` cells are dropped; with the released CSV none are. The output is a
304-by-32060 AnnData of summed raw counts.

Downstream processing that produced the model's HDF5 input (gene filtering to 31,767
genes, the per-million and log1p layers, the GRCz11 intervals, and the chromosome split)
is not reproduced here. See the README section "Reproducing the training target".

Usage:
    python build_pseudobulk.py \
        --atlas /path/to/zf_atlas_full_v4_release.h5ad \
        --annotation annotation_fine_celltypes.csv \
        --out zebrahub_pseudobulk_counts.h5ad

Add ``--compare /path/to/zebrahub_aggregated.h5ad`` to check the summed counts against a
reference target. Alignment there must use the reference's ``var['gene']`` column, not its
var index: a few percent of index labels carry permuted duplicate-symbol suffixes.
"""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

N_CELLS = 120_444
N_LABELS = 154
N_PSEUDOBULKS = 304
LABEL_COL = "zebrafish_anatomy_ontology_class"


def build(atlas_path, annotation_path, min_cells):
    adata = ad.read_h5ad(atlas_path)
    if "counts" not in adata.layers:
        raise SystemExit(f"{atlas_path} has no layers['counts']; need the raw-count atlas.")

    annot = pd.read_csv(annotation_path).set_index("cell_id")
    missing = adata.obs_names.difference(annot.index)
    if len(missing):
        raise SystemExit(f"{len(missing)} atlas cells are absent from the annotation CSV, "
                         f"e.g. {list(missing[:3])}.")

    # The fine label and the timepoint are taken from the CSV, keyed by barcode. The
    # atlas' own zebrafish_anatomy_ontology_class column is the coarse label and is not used.
    adata.obs["fine_label"] = annot.loc[adata.obs_names, LABEL_COL].values
    adata.obs["timepoint"] = annot.loc[adata.obs_names, "timepoint"].values
    if adata.obs[["fine_label", "timepoint"]].isna().any().any():
        raise SystemExit("Some cells have no fine label or timepoint after the join.")

    # Sum raw counts over each (timepoint, fine label) group, as the training pipeline did.
    adata.X = adata.layers["counts"]
    agg = sc.get.aggregate(adata, by=["timepoint", "fine_label"], func="sum")
    agg.X = agg.layers["sum"]
    n_cells = adata.obs.groupby(["timepoint", "fine_label"], observed=True).size()
    agg.obs["n_cells"] = n_cells.reindex(
        list(zip(agg.obs["timepoint"], agg.obs["fine_label"]))).values

    keep = agg.obs["n_cells"] >= min_cells
    agg = agg[keep].copy()
    return adata, agg


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    ap.add_argument("--atlas", required=True,
                    help="zf_atlas_full_v4_release.h5ad (figshare 20510367)")
    ap.add_argument("--annotation", default=str(here / "annotation_fine_celltypes.csv"),
                    help="per-cell fine-label CSV (default: next to this script)")
    ap.add_argument("--out", default="zebrahub_pseudobulk_counts.h5ad")
    ap.add_argument("--min-cells", type=int, default=10)
    ap.add_argument("--compare", help="optional reference target .h5ad to check counts against")
    args = ap.parse_args()

    adata, agg = build(args.atlas, args.annotation, args.min_cells)

    n_pb = agg.n_obs
    n_lab = agg.obs["fine_label"].nunique()
    n_cells_total = int(agg.obs["n_cells"].sum())
    print(f"pseudobulks: {n_pb}  fine labels: {n_lab}  cells: {n_cells_total}")
    per_tp = agg.obs.groupby("timepoint", observed=True)["fine_label"].nunique()
    print("labels per timepoint:", per_tp.to_dict())

    assert n_pb == N_PSEUDOBULKS, f"expected {N_PSEUDOBULKS} pseudobulks, got {n_pb}"
    assert n_lab == N_LABELS, f"expected {N_LABELS} fine labels, got {n_lab}"
    assert n_cells_total == N_CELLS, f"expected {N_CELLS} cells, got {n_cells_total}"
    assert int(agg.obs["n_cells"].min()) >= args.min_cells

    if args.compare:
        ref = ad.read_h5ad(args.compare)
        gene = ref.var["gene"].values if "gene" in ref.var else ref.var_names.values
        shared = [g for g in gene if g in set(agg.var_names)]
        a = agg[:, shared].layers["sum"]
        rcol = {g: i for i, g in enumerate(gene)}
        r = ref.layers["counts"] if "counts" in ref.layers else ref.X
        r = r[:, [rcol[g] for g in shared]]
        a = np.asarray(a.todense()) if hasattr(a, "todense") else np.asarray(a)
        r = np.asarray(r.todense()) if hasattr(r, "todense") else np.asarray(r)
        print(f"compare on {len(shared)} shared genes: "
              f"total abs diff = {np.abs(a.sum(0) - r.sum(0)).sum():.0f}")

    agg.write_h5ad(args.out)
    print(f"wrote {args.out}  ({agg.n_obs} x {agg.n_vars})")


if __name__ == "__main__":
    main()
