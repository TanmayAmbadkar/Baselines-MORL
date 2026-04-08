#!/bin/bash
# Run all Humanoid training scripts in parallel

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$SCRIPT_DIR/../logs"
PYTHON_PATH="/opt/anaconda3/envs/rewarddecomp/bin/python"

echo "Starting Humanoid scripts in parallel... Logs in logs/"

$PYTHON_PATH -u "$SCRIPT_DIR/train_gpi_ls_humanoid.py" --eval > "$SCRIPT_DIR/../logs/gpi_ls_humanoid.log" 2>&1 &
sleep 10
$PYTHON_PATH -u "$SCRIPT_DIR/train_morld_humanoid.py" --eval > "$SCRIPT_DIR/../logs/morld_humanoid.log" 2>&1 &
sleep 10
$PYTHON_PATH -u "$SCRIPT_DIR/train_capql_humanoid.py" --eval > "$SCRIPT_DIR/../logs/capql_humanoid.log" 2>&1 &
sleep 10
$PYTHON_PATH -u "$SCRIPT_DIR/train_pgmorl_humanoid.py" --eval > "$SCRIPT_DIR/../logs/pgmorl_humanoid.log" 2>&1 &

echo "All Humanoid processes started in background."
echo "You can monitor logs in the logs/ directory."
