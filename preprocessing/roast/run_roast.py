"""Run the original ROAST routines in a private working directory."""
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess


def stage_scan(source, target):
    opener = gzip.open if source.suffix.lower() == ".gz" else open
    with opener(source, "rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)


def run(t1, t2, resources, work, config, matlab, extras=()):
    for name in ("start_seg.m", "electrodePlacement.m", "lib/spm12/spm.m"):
        if not (resources / name).is_file():
            raise FileNotFoundError(resources / name)
    stage_scan(t1, work / "head.nii")
    if t2 is not None:
        stage_scan(t2, work / "t2.nii")
    env = dict(
        os.environ,
        BRAINLFNET_ROAST=str(resources),
        BRAINLFNET_CONFIG=str(config),
        BRAINLFNET_EXTRAS=json.dumps(extras),
        BRAINLFNET_STAGE=str(work),
    )
    subprocess.run(
        [matlab, "-batch", "prepare_head"], check=True, cwd=Path(__file__).resolve().parent, env=env
    )
    return work / "seg_SPM_masks.nii", work / "head_lf_mask_elec.nii", {}
