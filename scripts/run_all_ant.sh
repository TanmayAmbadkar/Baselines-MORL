#!/bin/bash
# Run all Ant training scripts in parallel

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$SCRIPT_DIR/../logs"
PYTHON_PATH="/opt/anaconda3/envs/rewarddecomp/bin/python"

echo "Starting Ant scripts in parallel... Logs in logs/"

$PYTHON_PATH -u "$SCRIPT_DIR/train_gpi_ls_ant.py" --eval > "$SCRIPT_DIR/../logs/gpi_ls_ant.log" 2>&1 &
sleep 10
$PYTHON_PATH -u "$SCRIPT_DIR/train_morld_ant.py" --eval > "$SCRIPT_DIR/../logs/morld_ant.log" 2>&1 &
sleep 10
$PYTHON_PATH -u "$SCRIPT_DIR/train_capql_ant.py" --eval > "$SCRIPT_DIR/../logs/capql_ant.log" 2>&1 &
sleep 10
$PYTHON_PATH -u "$SCRIPT_DIR/train_pgmorl_ant.py" --eval > "$SCRIPT_DIR/../logs/pgmorl_ant.log" 2>&1 &

echo "All Ant processes started in background."
echo "You can monitor logs in the logs/ directory."
