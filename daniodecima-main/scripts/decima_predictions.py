# Given an hdf5 file created by write_hdf5.py, make predictions for all the genes

import numpy as np
import anndata
import os, sys
import torch
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--device", 
                    help="which gpu to use",
                    type=int)
parser.add_argument("--ckpts", help="Path to the model checkpoint", nargs='+')
parser.add_argument("--h5_file", 
                    help="Path to h5 file indexed by genes")
parser.add_argument("--matrix_file", 
                    help="Path to h5ad file containing genes to predict")
parser.add_argument("--out_file", 
                    help="Output file path")
parser.add_argument("--max_seq_shift", 
                    help="Maximum jitter for augmentation", default=0, type=int)

args = parser.parse_args()


torch.set_float32_matmul_precision("medium")
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
device = torch.device(0)

print('Load checkpoint and extract weights/params')
ckpt = torch.load(args.ckpts[0], map_location='cpu')
state_dict = ckpt['state_dict']
model_params = ckpt['hyper_parameters']['model_params']
train_params = ckpt['hyper_parameters']['train_params']
data_params = ckpt['hyper_parameters'].get('data_params', {})

#load decima-specific code
src_dir = f'{os.path.dirname(__file__)}/../src/decima/'
sys.path.insert(0, src_dir)  # before installed lightning pkg
from read_hdf5 import HDF5Dataset, list_genes
from lightning import LightningModel
from decima_model import skip_pretrained_init

print("Loading anndata")
ad = anndata.read_h5ad(args.matrix_file)
assert np.all(list_genes(args.h5_file, key=None) == ad.var_names.tolist())

print("Making dataset")
ds = HDF5Dataset(
    key=None,
    h5_file=args.h5_file,
    ad=ad,
    seq_len=524288,
    max_seq_shift=args.max_seq_shift,
)

print("Instantiate and load model")
with skip_pretrained_init():
    # The state_dict below replaces every parameter, so the init-weight
    # fetch is wasted and needs a path external users do not have.
    model = LightningModel(model_params, train_params, data_params)
model.load_state_dict(state_dict)
model.eval()
models = [model.to(device)]

print("Computing predictions")
preds = np.stack([m.predict_on_dataset(ds, devices=0, batch_size=6, num_workers=16) for m in models]).mean(0).T
ad.layers['preds'] = preds

print("Computing correlations per gene")
ad.var["pearson"] = [np.corrcoef(ad.X[:, i], ad.layers["preds"][:, i])[0, 1] for i in range(ad.shape[1])]
ad.var["size_factor_pearson"] = [np.corrcoef(ad.X[:, i], ad.obs['size_factor'])[0, 1] for i in range(ad.shape[1])]
print(f"Mean Pearson Correlation per gene: True: {ad.var.pearson.mean().round(2)} Size Factor: {ad.var.size_factor_pearson.mean().round(2)}")

print("Computing correlation per track")
for dataset in ad.var.dataset.unique():
    key = f"{dataset}_pearson"
    ad.obs[key] = [np.corrcoef(ad[i, ad.var.dataset==dataset].X, ad[i, ad.var.dataset==dataset].layers["preds"])[0, 1] for i in range(ad.shape[0])]
    print(f"Mean Pearson Correlation per pseudobulk over {dataset} genes: {ad.obs[key].mean().round(2)}")


print("Saved")
ad.write_h5ad(args.out_file)
