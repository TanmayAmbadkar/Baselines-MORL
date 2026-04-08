#!/bin/bash

# Humanoid-v4 sweep for CAPQL and PGMORL
# 3 seeds each

ENV_ID="mo-humanoid-v4"
SEEDS=(0 1 2)
STEPS=1500000
LOG_DIR="logs_humanoid_v4_sweep"

mkdir -p $LOG_DIR

for seed in "${SEEDS[@]}"; do
    # Launch Vectorized CAPQL
    echo "Launching CAPQL for $ENV_ID seed $seed..."
    WANDB_MODE=online /opt/anaconda3/envs/rewarddecomp/bin/python -u scripts/train_capql_vectorized.py \
        --env-id "$ENV_ID" \
        --total-timesteps "$STEPS" \
        --seed "$seed" \
        --num-envs 8 \
        --eval > "$LOG_DIR/capql_${ENV_ID}_s${seed}.log" 2>&1 &
    sleep 5

    # Launch PGMORL
    echo "Launching PGMORL for $ENV_ID seed $seed..."
    WANDB_MODE=online /opt/anaconda3/envs/rewarddecomp/bin/python -u scripts/train_pgmorl_humanoid.py \
        --env-id "$ENV_ID" \
        --total-timesteps "$STEPS" \
        --seed "$seed" \
        --eval > "$LOG_DIR/pgmorl_${ENV_ID}_s${seed}.log" 2>&1 &
    sleep 5
done

echo "Humanoid-v4 sweeps launched. Logs in $LOG_DIR/"
