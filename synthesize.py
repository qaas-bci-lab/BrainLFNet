"""Export a tES magnitude, single-column magnitude or TI envelope as NIfTI."""
import argparse
import json
from pathlib import Path

from brainlfnet.nifti import load_prediction, export_map
from brainlfnet.synthesis import synthesize_tes, synthesize_ti


def unique_pairs(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Repeated JSON key")
    return dict(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--montage", type=Path, help="See examples/tes.json and examples/ti.json")
    group.add_argument("--column", help="Active electrode name, e.g. C3")
    args = parser.parse_args()
    data, names, geo = load_prediction(args.prediction)
    if args.column:
        if args.column not in names:
            raise ValueError("Requested active electrode is not in the prediction")
        values = data[:, names.index(args.column)]
    else:
        spec = json.loads(args.montage.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)
        if set(spec) == {"currents_mA"}:
            values = synthesize_tes(data, spec["currents_mA"], names)
        elif set(spec) == {"carrier_1_mA", "carrier_2_mA"}:
            values = synthesize_ti(data, spec["carrier_1_mA"], spec["carrier_2_mA"], names)
        else:
            raise ValueError("Expected currents_mA or both carrier_1_mA and carrier_2_mA")
    export_map(args.output, values, geo)
    print(f"Saved {args.output} (V/m)")


if __name__ == "__main__":
    main()
