#!/bin/bash

# PGMORL 5-seed performance sweep runner
PYTHON_PATH="/opt/anaconda3/envs/rewarddecomp/bin/python"
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
LOG_DIR="$SCRIPT_DIR/../logs_pgmorl_sweep"

mkdir -p "$LOG_DIR"

echo "Starting PGMORL performance sweep (25 runs)..."
echo "Logs will be stored in: $LOG_DIR"

# Configurations: script_name total_timesteps label
configs=(
    "train_pgmorl_hopper_2obj.py 1500000 hopper2"
    "train_pgmorl_hopper.py 2000000 hopper3"
    "train_pgmorl_ant_2obj.py 1500000 ant2"
    "train_pgmorl_ant.py 2000000 ant3"
    "train_pgmorl_humanoid.py 1500000 humanoid2"
)

for config in "${configs[@]}"; do
    # Correct way to read space-separated values in bash
    set -- $config
    script=$1
    timesteps=$2
    label=$3
    
    for seed in {0..4}; do
        echo "Launching $label (Seed $seed) for $timesteps steps..."
        $PYTHON_PATH -u "$SCRIPT_DIR/$script" \
            --total-timesteps "$timesteps" \
            --seed "$seed" \
            --eval > "$LOG_DIR/${label}_seed${seed}.log" 2>&1 &
        
        # Stagger starts to prevent wandb initialization pile-up
        sleep 15
    done
done

echo "All sweep processes launched."
