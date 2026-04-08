#!/bin/bash

# Vectorized GPI-LS Sweep Script (Multi-Objective Hopper)
# 3 Seeds, 8 Environments each

mkdir -p vectorized_log_gpi-ls

echo "Starting 3-seed vectorized sweep for mo-hopper-v5..."

# Seed 0
echo "Launching Seed 0..."
nohup /opt/anaconda3/envs/rewarddecomp/bin/python -u scripts/train_gpi_ls_hopper_vectorized.py \
    --total-timesteps 2000000 \
    --seed 0 \
    --num-envs 8 \
    --eval > vectorized_log_gpi-ls/gpi_ls_hopper_vectorized_s0.log 2>&1 &

# Seed 1
echo "Launching Seed 1..."
nohup /opt/anaconda3/envs/rewarddecomp/bin/python -u scripts/train_gpi_ls_hopper_vectorized.py \
    --total-timesteps 2000000 \
    --seed 1 \
    --num-envs 8 \
    --eval > vectorized_log_gpi-ls/gpi_ls_hopper_vectorized_s1.log 2>&1 &

# Seed 2
echo "Launching Seed 2..."
nohup /opt/anaconda3/envs/rewarddecomp/bin/python -u scripts/train_gpi_ls_hopper_vectorized.py \
    --total-timesteps 2000000 \
    --seed 2 \
    --num-envs 8 \
    --eval > vectorized_log_gpi-ls/gpi_ls_hopper_vectorized_s2.log 2>&1 &

echo "All 3 seeds launched. Monitoring in vectorized_log_gpi-ls/"
