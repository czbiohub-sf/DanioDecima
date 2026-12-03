#!/usr/bin/env python3
"""Write highly_variable_genes.txt, the gene list behind the 1,135 attribution test genes.

The attribution analysis keeps a test gene only if it is in this list. The list is
scanpy's highly-variable-gene call on the processed training target (304 pseudobulks by
31,767 genes; X is log1p of counts per million):

    sc.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=5, min_disp=0.5)

Input: the processed target ``zebrahub_aggregated.h5ad``. The original call, in
``zebrafish_data_exploration.ipynb``, ran on a prediction output whose X is that same
matrix.

The copy of highly_variable_genes.txt next to this script was regenerated on 2026-12-03
with scanpy 1.10.4, because the original file was not kept. It holds 8,579 genes. Of the
3,483 test genes in the attribution table (column ``gene``), 1,135 are in the list, the
number that the paper reports.

Usage:
    python build_highly_variable_genes.py --target zebrahub_aggregated.h5ad \
        --out highly_variable_genes.txt

Add ``--check highly_variable_genes.txt`` to compare the result with an existing list.
The call can depend on the scanpy version, so run the check when you change environment.
"""
import argparse

import anndata as ad
import scanpy as sc


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="zebrahub_aggregated.h5ad")
    ap.add_argument("--out", default="highly_variable_genes.txt")
    ap.add_argument("--check", help="existing list to compare the result against")
    args = ap.parse_args()

    adata = ad.read_h5ad(args.target)
    sc.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=5, min_disp=0.5)
    hvg = adata.var.index[adata.var["highly_variable"]].tolist()
    print(f"scanpy {sc.__version__}  genes: {adata.n_vars}  highly variable: {len(hvg)}")

    if args.check:
        with open(args.check) as fh:
            ref = [line.strip() for line in fh if line.strip()]
        only_new, only_ref = set(hvg) - set(ref), set(ref) - set(hvg)
        print(f"compared with {args.check}: {len(ref)} genes there, "
              f"{len(only_new)} only in the new list, {len(only_ref)} only in the old list")
        if only_new or only_ref:
            raise SystemExit("The lists differ. Nothing was written.")

    with open(args.out, "w") as fh:
        fh.writelines(gene + "\n" for gene in hvg)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
