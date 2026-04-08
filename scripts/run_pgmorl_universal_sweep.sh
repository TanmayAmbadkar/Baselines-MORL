#!/bin/bash

# Universal PG-MORL Sweep with EXACT C-MORL DNA
# 512 steps/iter, 8 envs (Batch Size 4096)
# FP32 maintained for M3 Ultra performance

LOG_DIR="logs_pgmorl_universal_sweep_exact_cmorl"
mkdir -p "$LOG_DIR"

PYTHON_BIN="/opt/anaconda3/envs/rewarddecomp/bin/python"
STEPS_PER_ITER=512
NUM_ENVS=8
SEEDS=(0 1 2)

ENVS=("mo-hopper-v5" "mo-hopper-2obj-v5" "mo-ant-v5" "mo-ant-2obj-v5" "mo-humanoid-v5")

for env in "${ENVS[@]}"; do
    # Exact hyperparameters from C-MORL scripts/morl-run.py
    case "$env" in
        "mo-hopper-v5"|"mo-ant-v5")
            # 3rd-Objective (75% warmup: 1.5M/2.0M, Pop 6, Delta 0.2, Range 0.2-0.8)
            # Note: delta_w=0.2 is used to ensure valid interior points in [0.2, 0.8] simplex grid
            steps=2000000
            warmup_iters=61
            pop_size=6
            delta_w=0.2
            min_w=0.2
            max_w=0.8
            ;;
        "mo-hopper-2obj-v5")
            # Hopper-2D (66.7% warmup: 1.0M/1.5M, Pop 5, Delta 0.2, Range 0-1)
            steps=1500000
            warmup_iters=49
            pop_size=5
            delta_w=0.2
            min_w=0.0
            max_w=1.0
            ;;
        "mo-ant-2obj-v5")
            # Ant-2D (66.7% warmup: 1.0M/1.5M, Pop 5, Delta 0.5, Range 0-1)
            steps=1500000
            warmup_iters=49
            pop_size=5
            delta_w=0.5
            min_w=0.0
            max_w=1.0
            ;;
        "mo-humanoid-v5")
            # Humanoid (66.7% warmup: 1.0M/1.5M, Pop 5, Delta 0.2, Range 0-1)
            steps=1500000
            warmup_iters=49
            pop_size=5
            delta_w=0.2
            min_w=0.0
            max_w=1.0
            ;;
    esac
    
    for seed in "${SEEDS[@]}"; do
        echo "Launching PGMORL for $env seed $seed ($steps steps, $warmup_iters warmup iters, delta $delta_w, range $min_w-$max_w)..."
        WANDB_MODE=online "$PYTHON_BIN" -u scripts/train_pgmorl_sweep.py \
            --env-id "$env" \
            --total-timesteps "$steps" \
            --seed "$seed" \
            --num-envs "$NUM_ENVS" \
            --steps-per-iteration "$STEPS_PER_ITER" \
            --warmup-iterations "$warmup_iters" \
            --pop-size "$pop_size" \
            --delta-weight "$delta_w" \
            --min-weight "$min_w" \
            --max-weight "$max_w" \
            --eval > "$LOG_DIR/pgmorl_${env}_s${seed}.log" 2>&1 &
        
        # Staggered start to prevent CPU spike during initialization
        sleep 5
    done
done

echo "All 15 Exact C-MORL PGMORL sweep processes launched. Monitoring logs in $LOG_DIR/..."
