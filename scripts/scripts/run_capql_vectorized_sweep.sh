#!/bin/bash

# Optimized Vectorized CAPQL sweep for 5 environments
# 3 seeds each, 8 environments per seed
# Budgets: 1.5M steps for 2-obj/Humanoid, 2M steps for 3-obj Ant/Hopper

ENVS=("mo-hopper-2obj-v5" "mo-ant-2obj-v5" "mo-humanoid-v5" "mo-hopper-v5" "mo-ant-v5")
STEPS=(1500000 1500000 1500000 2000000 2000000)
SEEDS=(0 1 2)
NUM_ENVS=8
LOG_DIR="vectorized_log_capql"

mkdir -p $LOG_DIR

for i in "${!ENVS[@]}"; do
    env="${ENVS[$i]}"
    step="${STEPS[$i]}"
    for seed in "${SEEDS[@]}"; do
        echo "Launching CAPQL for $env seed $seed with $step steps..."
        WANDB_MODE=online /opt/anaconda3/envs/rewarddecomp/bin/python -u scripts/train_capql_vectorized.py \
            --env-id "$env" \
            --total-timesteps "$step" \
            --seed "$seed" \
            --num-envs "$NUM_ENVS" \
            --eval > "$LOG_DIR/capql_${env}_vectorized_s${seed}.log" 2>&1 &
        sleep 5 # Staggered start to avoid initialization collisions
    done
done

echo "All 15 vectorized CAPQL runs launched. Logs in $LOG_DIR/"
