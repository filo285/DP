"""Isolated study-three launcher with a five-hour process runtime cap."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'summarize'])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--data-root')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-hours', type=float, default=5)
    args = parser.parse_args()
    if not 0 < args.max_hours <= 5:
        parser.error('--max-hours must be greater than zero and at most five')
    experiment = ROOT / 'runs/active_learning/experiment_v3'
    study = ROOT / 'runs/active_learning/study_v3'
    command = [sys.executable, '-u', str(ROOT/'scripts/run_active_learning.py'), args.action]
    if args.action == 'prepare':
        command += ['--config', str(ROOT/'configs/active_learning_study3.json'), '--output', str(experiment)]
    elif args.action == 'run':
        command += ['--experiment', str(experiment), '--output', str(study), '--device', args.device]
        if args.resume:
            command += ['--resume']
    else:
        command += ['--experiment', str(experiment), '--study', str(study), '--output', str(ROOT/'runs/active_learning/summary_val_v3')]
    if args.data_root:
        command += ['--data-root', args.data_root]
    process = subprocess.Popen(command, cwd=ROOT)
    try:
        return process.wait(timeout=args.max_hours*3600 if args.action == 'run' else None)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        print('Stopped. Completed stages are retained; an unfinished fit restarts with --resume.', flush=True)
        return 124

if __name__ == '__main__':
    sys.exit(main())
