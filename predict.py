"""Predict a leadfield for aligned tissue and electrode masks."""
import argparse
import torch
from brainlfnet.inference import predict, WEIGHTS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tissue", required=True, help="RAS+ tissue labels (0–5)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--electrodes", help="Aligned default cap labels, including Iz")
    source.add_argument("--reference-mask", help="Binary Iz mask for use without a cap")
    parser.add_argument("--active-mask", nargs=2, action="append", metavar=("NAME", "FILE"),
                        help="Custom active site and binary NIfTI mask. Repeat for more sites.")
    parser.add_argument("--valid-mask", help="Optional binary evaluation support")
    parser.add_argument("--only", nargs="+", help="Default cap sites to predict, e.g. C3 Fp2")
    parser.add_argument("--checkpoint", default=WEIGHTS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", required=True, help="New directory, must not already exist")
    args = parser.parse_args()
    masks = args.active_mask or []
    del args.active_mask
    if len(dict(masks)) != len(masks):
        parser.error("Repeated active mask name")
    if args.reference_mask and (not masks or args.only):
        parser.error("--reference-mask requires --active-mask and cannot be used with --only")
    print(predict(**vars(args), active_masks=dict(masks)))
