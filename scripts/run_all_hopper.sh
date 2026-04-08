#!/bin/bash
# Run all Hopper training scripts in parallel

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$SCRIPT_DIR/../logs"

PYTHON_PATH="/opt/anaconda3/envs/rewarddecomp/bin/python"

echo "Starting Hopper scripts in parallel... Logs in logs/"

# 3-objective variants
$PYTHON_PATH -u "$SCRIPT_DIR/train_gpi_ls_hopper.py" --eval > "$SCRIPT_DIR/../logs/gpi_ls_hopper.log" 2>&1 &
sleep 10
$PYTHON_PATH -u "$SCRIPT_DIR/train_morld_hopper.py" --eval > "$SCRIPT_DIR/../logs/morld_hopper.log" 2>&1 &
sleep 10
$PYTHON_PATH -u "$SCRIPT_DIR/train_capql_hopper.py" --eval > "$SCRIPT_DIR/../logs/capql_hopper.log" 2>&1 &
sleep 10
$PYTHON_PATH -u "$SCRIPT_DIR/train_pgmorl_hopper.py" --eval > "$SCRIPT_DIR/../logs/pgmorl_hopper.log" 2>&1 &
sleep 10

# 2-objective variants
$PYTHON_PATH -u "$SCRIPT_DIR/train_gpi_ls_hopper_2obj.py" --eval > "$SCRIPT_DIR/../logs/gpi_ls_hopper_2obj.log" 2>&1 &
sleep 10
$PYTHON_PATH -u "$SCRIPT_DIR/train_morld_hopper_2obj.py" --eval > "$SCRIPT_DIR/../logs/morld_hopper_2obj.log" 2>&1 &
sleep 10
$PYTHON_PATH -u "$SCRIPT_DIR/train_capql_hopper_2obj.py" --eval > "$SCRIPT_DIR/../logs/capql_hopper_2obj.log" 2>&1 &
sleep 10
$PYTHON_PATH -u "$SCRIPT_DIR/train_pgmorl_hopper_2obj.py" --eval > "$SCRIPT_DIR/../logs/pgmorl_hopper_2obj.log" 2>&1 &

echo "All Hopper processes started in background."
echo "You can monitor logs in the logs/ directory."
