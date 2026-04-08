#!/bin/bash

# Vectorized 3-objective sweep for mo-ant-v5 and mo-hopper-v5
# 3 seeds each, 8 environments per seed, 2M steps

ENVS=("mo-ant-v5" "mo-hopper-v5")
SEEDS=(0 1 2)
NUM_ENVS=8
STEPS=2000000
LOG_DIR="vectorized_log_gpi-ls"

mkdir -p $LOG_DIR

for env in "${ENVS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        echo "Launching $env seed $seed..."
        WANDB_MODE=online /opt/anaconda3/envs/rewarddecomp/bin/python -u scripts/train_gpi_ls_vectorized.py \
            --env-id $env \
            --total-timesteps $STEPS \
            --seed $seed \
            --num-envs $NUM_ENVS \
            --eval > "$LOG_DIR/gpi_ls_${env}_vectorized_s${seed}.log" 2>&1 &
        sleep 5 # Brief pause to stagger initialization
    done
done

echo "All 3-objective vectorized runs launched."
