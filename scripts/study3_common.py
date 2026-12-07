"""Shared paths and setup for the study-three scripts."""
from datetime import datetime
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


def _prepare(data_root):
    from dp2.active_learning.protocol import prepare_experiment
    print(f"Preparing {EXPERIMENT} from {CONFIG.name} (data: {data_root})", flush=True)
    return prepare_experiment(EXPERIMENT, json.loads(PATHS.read_text()),
                              json.loads(CONFIG.read_text()), data_root)


def load_experiment(data_root):
    """Open experiment_v3, preparing it first if needed.

    The configuration is frozen at preparation. If the config file changed
    since then and the study has not started, the old experiment is renamed
    (kept, not deleted) and a new one is prepared from the current file. Once
    the study exists a changed config is refused, so results never mix two
    protocols.
    """
    from dp2.active_learning.protocol import Experiment
    if not (EXPERIMENT / "protocol.json").exists():
        if EXPERIMENT.exists():
            raise SystemExit(f"{EXPERIMENT} exists but preparation did not finish. Delete it and run again.")
        return _prepare(data_root)
    experiment = Experiment(EXPERIMENT, data_root)
    if experiment.config == json.loads(CONFIG.read_text()):
        return experiment
    if STUDY.exists():
        raise SystemExit(
            f"{CONFIG.name} changed after {EXPERIMENT.name} was prepared, and {STUDY.name} already uses it.\n"
            f"Either restore the configuration used by the study, or move {STUDY} and {EXPERIMENT} "
            f"aside to start a new study.")
    archived = EXPERIMENT.with_name(f"{EXPERIMENT.name}_old_{datetime.now():%Y%m%d_%H%M%S}")
    EXPERIMENT.rename(archived)
    print(f"{CONFIG.name} changed since preparation; previous experiment kept as {archived.name}", flush=True)
    return _prepare(data_root)
