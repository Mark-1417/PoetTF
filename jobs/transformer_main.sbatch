#!/bin/bash
#SBATCH --job-name=poetry-main
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

source ~/project/miniconda3/etc/profile.d/conda.sh
conda activate poetry

cd ~/project/poetry/pytorch_peot_rnn-main
mkdir -p logs

python run_pipeline.py \
  --preset e1 \
  --run-name "${SLURM_JOB_NAME}-${SLURM_JOB_ID}" \
  --output-root runs \
  --data-path data/processed/all.jsonl \
  --test-set evaluation/test_set.jsonl \
  --epochs 50 \
  --batch-size 64 \
  --lr 0.0003 \
  --weight-decay 0.01 \
  --patience 5 \
  --min-delta 0.0 \
  --temperature 0.9 \
  --top-k 50 \
  --top-p 0.95 \
  --num-beams 1 \
  --repetition-penalty 1.1 \
  --no-repeat-ngram-size 2
