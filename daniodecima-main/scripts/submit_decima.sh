#!/bin/bash
#SBATCH --job-name=decima
#SBATCH --partition=gpu            # Partition (queue) name
#SBATCH --nodes=1                    # Request 4 nodes
#SBATCH --ntasks=1                   # Request 4 tasks
#SBATCH --gres=gpu:2                # Request 2 GPUs (of any type)
#SBATCH --constraint="h100|h200"      # Only nodes with GPUs labeled h100 OR h200
#SBATCH --cpus-per-task=8          # Number of CPU cores per task (adjust as needed)
#SBATCH --mem=100G                   # Total memory per node (adjust as needed)
#SBATCH --time=48:00:00              # Time limit (2 days)
#SBATCH --output=logs/decima_finetune_%A_%a.out
#SBATCH --error=logs/decima_finetune_%A_%a.err

# Load necessary modules (adjust based on your cluster setup)
module load anaconda/latest

# Activate your conda environment
source activate pytorch  # Replace with your environment name

# Set environment variables for PyTorch DDP
export NCCL_DEBUG=INFO
export PYTHONFAULTHANDLER=1

# Set variables
scripts_dir="/hpc/mydata/mathias.voges/Projects/research/seq2fun/step/daniodecima-main/scripts"
save_dir="/hpc/mydata/mathias.voges/Projects/research/seq2fun/step/data/"
lr=3e-5
weight=1e-4
grad=5
bs=4
rep=0

# Use SLURM_ARRAY_TASK_ID as the replicate number
name="decima_v20250330_pretrained-human_rep${rep}_smooth-gp-01"

# Run the fine-tuning script
# NOTE: finetune.py did not produce the released DanioDecima checkpoints. To reproduce
# them, use submit_decima_finetune.sh, which runs decima_finetune.py.
python ${scripts_dir}/finetune.py \
    --name ${name} \
    --dir ${save_dir} \
    --lr ${lr} \
    --weight ${weight} \
    --grad ${grad} \
    --replicate ${rep} \
    --bs ${bs} \
    --init_mode pretrained \
    --pretrained_source wandb-human \
    --wandb_project grelu/borzoi \
    --checkpoint_path None