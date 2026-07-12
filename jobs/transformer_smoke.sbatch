#!/bin/bash
#SBATCH --job-name=poetry-smoke
#SBATCH --partition=gpu
#SBATCH --account=CHANGE_ME
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

source ~/project/miniconda3/etc/profile.d/conda.sh
conda activate poetry

cd ~/project/poetry/pytorch_peot_rnn-main
mkdir -p logs

python run_pipeline.py \
  --preset e0 \
  --run-name "${SLURM_JOB_NAME}-${SLURM_JOB_ID}" \
  --output-root runs \
  --data-path data/processed/all.jsonl \
  --test-set evaluation/test_set.jsonl \
  --epochs 2 \
  --batch-size 32 \
  --lr 0.0003 \
  --weight-decay 0.01 \
  --patience 3 \
  --min-delta 0.0 \
  --temperature 1.0 \
  --top-k 0 \
  --top-p 1.0 \
  --num-beams 1 \
  --repetition-penalty 1.1 \
  --no-repeat-ngram-size 2
