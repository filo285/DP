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


STUDY_EXT = BASE / "study_v3_ext"
SUMMARY_EXT = BASE / "summary_val_v3_ext"


def load_metadata(data_root):
    """Image-level labels from the EDA master tables (glaucoma, split, mask vCDR).

    Keys follow the experiment's image IDs ("origa:001", "refuge:g0001"). Used
    only to describe selections and evaluation subgroups, never for acquisition.
    """
    from pathlib import Path as _Path
    import pandas as pd
    paths = json.loads(PATHS.read_text())
    frames = []
    for dataset in ("origa", "refuge"):
        table = pd.read_csv(_Path(data_root) / paths[f"{dataset}_table"], dtype=str, keep_default_na=False)
        ids = table["image_id"] if "image_id" in table else table.image_path.map(lambda p: _Path(p).stem)
        frames.append(pd.DataFrame({
            "image_id": dataset + ":" + ids,
            "glaucoma": table.get("glaucoma", pd.Series("", index=table.index)).str.lower().eq("true"),
            "vcdr_mask": pd.to_numeric(table.get("vertical_cdr_from_mask", pd.Series("", index=table.index)), errors="coerce")}))
    return pd.concat(frames, ignore_index=True).drop_duplicates("image_id").set_index("image_id")
