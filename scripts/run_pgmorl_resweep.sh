#!/bin/bash

# Configuration for PG-MORL Resweep (Reduced Batch Size, Fixed LogStd-1.0)
LOG_DIR="logs_pgmorl_resweep"
mkdir -p "$LOG_DIR"

PYTHON_BIN="/opt/anaconda3/envs/rewarddecomp/bin/python"
STEPS_PER_ITER=1024 # Slightly smaller batch size (default is 2048)
SEEDS=(0 1 2)

# 1. mo-ant-2obj-v5 (1.5M steps)
ENV_ID="mo-ant-2obj-v5"
STEPS=1500000
for seed in "${SEEDS[@]}"; do
    echo "Launching PGMORL for $ENV_ID seed $seed..."
    WANDB_MODE=online "$PYTHON_BIN" -u scripts/train_pgmorl_sweep.py \
        --env-id "$ENV_ID" \
        --total-timesteps "$STEPS" \
        --seed "$seed" \
        --steps-per-iteration "$STEPS_PER_ITER" \
        --eval > "$LOG_DIR/pgmorl_${ENV_ID}_s${seed}.log" 2>&1 &
    sleep 5
done

# 2. mo-humanoid-v4 (1.5M steps)
ENV_ID="mo-humanoid-v4"
STEPS=1500000
for seed in "${SEEDS[@]}"; do
    echo "Launching PGMORL for $ENV_ID seed $seed..."
    WANDB_MODE=online "$PYTHON_BIN" -u scripts/train_pgmorl_sweep.py \
        --env-id "$ENV_ID" \
        --total-timesteps "$STEPS" \
        --seed "$seed" \
        --steps-per-iteration "$STEPS_PER_ITER" \
        --eval > "$LOG_DIR/pgmorl_${ENV_ID}_s${seed}.log" 2>&1 &
    sleep 5
done

# 3. mo-ant-v5 (2.0M steps)
ENV_ID="mo-ant-v5"
STEPS=2000000
for seed in "${SEEDS[@]}"; do
    echo "Launching PGMORL for $ENV_ID seed $seed..."
    WANDB_MODE=online "$PYTHON_BIN" -u scripts/train_pgmorl_sweep.py \
        --env-id "$ENV_ID" \
        --total-timesteps "$STEPS" \
        --seed "$seed" \
        --steps-per-iteration "$STEPS_PER_ITER" \
        --eval > "$LOG_DIR/pgmorl_${ENV_ID}_s${seed}.log" 2>&1 &
    sleep 5
done

echo "All PG-MORL resweep processes launched. Monitoring logs in $LOG_DIR/..."
