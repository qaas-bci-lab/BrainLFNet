"""Prepare MRI-derived masks for BrainLFNet prediction."""
import argparse
import json
from pathlib import Path
import tempfile

from preprocessing.common import check_inputs, check_extra_names, export_inputs

CONFIG = Path(__file__).resolve().parent / "checkpoints" / "model_config.json"


def prepare(
    backend, t1, output_dir, roast_dir=None, t2=None, matlab=None, device=None, no_auto_crop=False,
    extra_electrodes=None,
):
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if backend == "nnunet":
        if t2 or matlab:
            raise ValueError("nnunet uses T1 only. Omit --t2 and --matlab.")
    elif backend == "roast":
        if not roast_dir:
            raise ValueError("--roast-dir is required for the roast backend")
        if device or no_auto_crop:
            raise ValueError("--device and --no-auto-crop apply only to nnunet")
    else:
        raise ValueError("Select roast or nnunet")
    t1 = Path(t1).resolve()
    t2 = Path(t2).resolve() if t2 else None
    resources = check_inputs(t1, t2, roast_dir)
    names = json.loads(CONFIG.read_text(encoding="utf-8"))["electrodes"]
    if len(set(names)) != 72 or len(names) != 72 or names[-1] != "Iz":
        raise ValueError("Invalid cap configuration")
    extras = check_extra_names(extra_electrodes, names, resources / "capInfo.xlsx")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        if backend == "roast":
            from preprocessing.roast.run_roast import run

            tissue, cap, details = run(t1, t2, resources, work, CONFIG, matlab or "matlab", extras)
        else:
            from preprocessing.nnunet.pipeline import run

            tissue, cap, details = run(t1, resources, work, names, device, not no_auto_crop, extras)
        stage = work / "prepared"
        stage.mkdir()
        details["scalp_overlap_voxels"] = export_inputs(tissue, cap, stage, names, extras)
        if extras:
            details["extra_electrodes"] = extras
        meta = dict(
            backend=backend,
            modalities=["T1", "T2"] if t2 else ["T1"],
            padding_voxels=10,
            electrodes=names,
            **details,
        )
        (stage / "preparation.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        stage.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("roast", "nnunet"))
    parser.add_argument("--t1", required=True)
    parser.add_argument("--extra-electrodes", nargs="+", metavar="NAME",
                        help="Additional 10-05 positions, e.g. AFp3h AFp4h")
    parser.add_argument("--t2", help="Optional second MRI for roast")
    parser.add_argument(
        "--roast-dir",
        help="Required ROAST root for roast. Optional local template folder for nnunet.",
    )
    parser.add_argument("--matlab", help="MATLAB executable for roast (default: matlab on PATH)")
    parser.add_argument("--device", help="nnunet device, e.g. cpu or cuda:0")
    parser.add_argument(
        "--no-auto-crop", action="store_true", help="Keep the input field of view with nnunet"
    )
    parser.add_argument("--output-dir", required=True, help="New directory")
    print(prepare(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
