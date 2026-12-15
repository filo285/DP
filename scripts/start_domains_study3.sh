#!/usr/bin/env bash
# Start the study-three per-domain evaluation in the background with a log file; survives logging out.
# Usage (activated environment): bash scripts/start_domains_study3.sh [--device cuda:0]
# Arguments are passed to scripts/evaluate_domains_study3.py.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
log="logs/domains3_$(date +%Y%m%d_%H%M%S).log"
nohup python -u scripts/evaluate_domains_study3.py "$@" > "$log" 2>&1 &
pid=$!
echo "$pid" > logs/domains3.pid
echo "Domain evaluation started, PID $pid"
echo "Log:    $log"
echo "Follow: tail -f $log"
echo "Stop:   kill \$(cat logs/domains3.pid)   (run again later to resume)"
