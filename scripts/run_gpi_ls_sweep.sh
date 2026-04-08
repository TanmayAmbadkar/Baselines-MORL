#!/bin/bash

# Sweep script for GPI-LS across 4 environments with 3 seeds each.
# Total 12 parallel processes.
# Each process is limited to 1 thread via torch.set_num_threads(1) in the python script.

ENVS=("hopper" "hopper_2obj" "ant" "humanoid")
SEEDS=(0 1 2)

mkdir -p logs

for env in "${ENVS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        echo "Starting GPI-LS for $env with seed $seed..."
        /opt/anaconda3/envs/rewarddecomp/bin/python -u scripts/train_gpi_ls_$env.py --seed $seed --eval > logs/gpi_ls_${env}_s${seed}.log 2>&1 &
        sleep 2 # Staggered start to avoid wandb/initialization collisions
    done
done

echo "All 12 GPI-LS processes started."
