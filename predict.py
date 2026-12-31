"""Predict a leadfield for aligned tissue and electrode masks."""
import argparse
import torch
from brainlfnet.inference import predict, predict_prepared, WEIGHTS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tissue", help="RAS+ tissue labels (0–5) for explicit mask inputs")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prepared-dir", help="Output directory of preprocess.py")
    source.add_argument("--electrodes", help="Aligned default cap labels, including Iz")
    source.add_argument("--reference-mask", help="Binary Iz mask for use without a cap")
    parser.add_argument("--active-mask", nargs=2, action="append", metavar=("NAME", "FILE"),
                        help="Custom active site and binary NIfTI mask. Repeat for more sites.")
    parser.add_argument("--valid-mask", help="Optional binary evaluation support")
    parser.add_argument("--only", nargs="+", help="Select prepared or default sites in this order")
    parser.add_argument("--checkpoint", default=WEIGHTS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", required=True, help="New directory, must not already exist")
    args = parser.parse_args()
    options = dict(only=args.only, valid_mask=args.valid_mask, checkpoint=args.checkpoint,
                   device=args.device)
    if args.prepared_dir is not None:
        if args.tissue or args.active_mask:
            parser.error("--prepared-dir cannot be combined with explicit input masks")
        print(predict_prepared(args.prepared_dir, args.output_dir, **options))
    else:
        if not args.tissue:
            parser.error("Supply --tissue when using explicit input masks")
        masks = args.active_mask or []
        if len(dict(masks)) != len(masks):
            parser.error("Repeated active mask name")
        if args.reference_mask and (not masks or args.only):
            parser.error("--reference-mask requires --active-mask and cannot be used with --only")
        print(predict(args.tissue, args.electrodes, args.output_dir, active_masks=dict(masks),
                      reference_mask=args.reference_mask, **options))
