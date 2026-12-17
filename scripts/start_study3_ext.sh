#!/usr/bin/env bash
# Start the study-three extension (mixed BALD) in the background with a log file; survives logging out.
# Usage (activated environment): bash scripts/start_study3_ext.sh [--device cuda:0] [step]
# Arguments are passed to scripts/run_study3_ext.py.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
log="logs/study3ext_$(date +%Y%m%d_%H%M%S).log"
nohup python -u scripts/run_study3_ext.py "$@" > "$log" 2>&1 &
pid=$!
echo "$pid" > logs/study3ext.pid
echo "Study 3 extension started, PID $pid"
echo "Log:    $log"
echo "Follow: tail -f $log"
echo "Stop:   kill \$(cat logs/study3ext.pid)   (run again later to resume)"
