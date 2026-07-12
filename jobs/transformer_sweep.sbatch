#!/bin/bash
#SBATCH --job-name=poetry-sweep
#SBATCH --partition=gpu
#SBATCH --account=CHANGE_ME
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

# 调参：先训练一次，再按解码参数做 sweep
python run_sweep.py \
  --mode both \
  --preset e1 \
  --model transformer \
  --run-name "${SLURM_JOB_NAME}-${SLURM_JOB_ID}" \
  --output-root runs \
  --data-path data/processed/all.jsonl \
  --train-data data/processed/train.jsonl \
  --valid-data data/processed/valid.jsonl \
  --test-set evaluation/test_set.jsonl \
  --epochs 50 \
  --batch-size 64 \
  --lr 0.0003 \
  --weight-decay 0.01 \
  --patience 5 \
  --min-delta 0.0 \
  --temperature 0.8 0.9 1.0 \
  --top-k 0 20 50 \
  --top-p 0.9 0.95 1.0 \
  --num-beams 1 3 \
  --repetition-penalty 1.0 1.1 \
  --no-repeat-ngram-size 2
