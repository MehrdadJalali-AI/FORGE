#!/usr/bin/env bash
#SBATCH --job-name=forge3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=forge3_%j.out
# add --partition / --account lines if your cluster needs them
cd "$SLURM_SUBMIT_DIR"
bash run_all.sh
