"""Shared paths and setup for the study-three scripts."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
sys.path.insert(0, str(ROOT / "src"))

BASE = ROOT / "runs/active_learning"
CONFIG = ROOT / "configs/active_learning_study3.json"
PATHS = ROOT / "configs/paths.json"
EXPERIMENT = BASE / "experiment_v3"
STUDY = BASE / "study_v3"
SUMMARY = BASE / "summary_val_v3"
PILOT = BASE / "pilot_v3"
DEFAULT_DATA_ROOT = "/home/marekfilo/datasets/diplomovka"


def add_common_arguments(parser):
    parser.add_argument("--device", default="cuda:1", help="Default: cuda:1")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                        help=f"Dataset root (default: {DEFAULT_DATA_ROOT})")


def load_experiment(data_root):
    """Open experiment_v3, preparing it first if it does not exist yet."""
    from dp2.active_learning.protocol import Experiment, prepare_experiment
    if (EXPERIMENT / "protocol.json").exists():
        experiment = Experiment(EXPERIMENT, data_root)
        frozen = json.loads(CONFIG.read_text())
        if experiment.config != frozen:
            print(f"WARNING: {CONFIG.name} changed after {EXPERIMENT.name} was prepared; "
                  f"the prepared (frozen) configuration is used. To apply the change, "
                  f"delete {EXPERIMENT} and {STUDY} and start again.", flush=True)
        return experiment
    if EXPERIMENT.exists():
        raise SystemExit(f"{EXPERIMENT} exists but preparation did not finish. Delete it and run again.")
    print(f"Preparing {EXPERIMENT} from {CONFIG.name} (data: {data_root})", flush=True)
    return prepare_experiment(EXPERIMENT, json.loads(PATHS.read_text()),
                              json.loads(CONFIG.read_text()), data_root)
