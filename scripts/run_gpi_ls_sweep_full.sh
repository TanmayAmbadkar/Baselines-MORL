#!/bin/bash

# Full Sweep script for GPI-LS across 5 environments with 3 seeds each.
# Total 15 parallel processes.
# Each process is limited to 1 thread via torch.set_num_threads(1) in the python script.

# Environments:
# Hopper-2 (2-obj): 1.5M steps -> scripts/train_gpi_ls_hopper_2obj.py
# Ant-2 (2-obj): 1.5M steps -> scripts/train_gpi_ls_ant_2obj.py
# Humanoid-2 (2-obj): 1.5M steps -> scripts/train_gpi_ls_humanoid.py
# Hopper-3 (3-obj): 2M steps -> scripts/train_gpi_ls_hopper.py
# Ant-3 (3-obj): 2M steps -> scripts/train_gpi_ls_ant.py

SCRIPTS=("train_gpi_ls_hopper_2obj" "train_gpi_ls_ant_2obj" "train_gpi_ls_humanoid" "train_gpi_ls_hopper" "train_gpi_ls_ant")
SEEDS=(0 1 2)

LOG_DIR="logs_gpi_ls_sweep"
mkdir -p $LOG_DIR

for script in "${SCRIPTS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        # Extract environment name from script name for logging
        env_name=$(echo $script | sed 's/train_gpi_ls_//')
        echo "Starting GPI-LS for $env_name with seed $seed..."
        /opt/anaconda3/envs/rewarddecomp/bin/python -u scripts/$script.py --seed $seed --eval > $LOG_DIR/gpi_ls_${env_name}_s${seed}.log 2>&1 &
        sleep 2 # Staggered start
    done
done

echo "All 15 GPI-LS processes started. Logs are in $LOG_DIR/"
